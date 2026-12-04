"""Closed-loop stochastic navigation over measured finite RGB/transition galleries."""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['VUSFA_ROOT']).resolve()
sys.path.insert(0,str(ROOT))
from vusfa.model import VUSFAModel

def load_model(path=None, device=None):
    path=Path(path) if path else Path(os.environ['VUSFA_MODEL'])
    with path.open('rb') as file:
        assert hashlib.file_digest(file,'sha256').hexdigest()=='b138f2be9f5f8bc225033d301ccca20d3b7d5e1ade20bf73cf9405e069ed1974'
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
    data=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    assert data['round']==1959
    m=VUSFAModel(data['config'])
    m.load_state_dict(data['model'])
    return m.requires_grad_(False).eval().to(device)

def expected_omega(head,mu,sigma):
    first,_,last=head
    m=F.linear(mu.double(),first.weight.double(),first.bias.double())
    sd=F.linear(sigma.double().square(),first.weight.double().square()).sqrt()
    t=m/sd.clamp_min(1e-14)
    mean=m*torch.special.ndtr(t)+sd*torch.exp(-.5*t.square())/np.sqrt(2*np.pi)
    return F.linear(torch.where(sd>0,mean,m.relu()),last.weight.double(),last.bias.double())

def yaw(a,b):
    return np.abs((a-b+180)%360-180)

def score(row,poses,distance,known):
    path=np.asarray(row['state_ids'])
    actions=row['actions']
    g=row['goal']
    walking=distance(path,np.full(len(path),g,dtype=int))
    heading=yaw(poses[path,3],poses[g,3])
    out=score_trace(walking,heading,actions)
    final=path[-1]
    refs=np.asarray(known,dtype=int)
    dist=distance(np.full(len(refs),final,dtype=int),refs) if len(refs) else np.empty(0)
    gap=yaw(poses[final,3],poses[refs,3])
    out.update(final_train_zone_ids=refs[(dist<=1)&(gap<25)].tolist(),
               final_train_distances_m=dist.tolist(),final_train_angles_deg=gap.tolist(),
               final_pose=poses[final].tolist(),path_m=float(np.linalg.norm(np.diff(poses[path][:,[0,2]],axis=0),axis=1).sum()))
    return out

def score_trace(walking,heading,actions):
    stopped=actions[-1]==4
    out=dict(steps=len(actions),stop=stopped,timeout=not stopped,final_distance_m=float(walking[-1]),
             final_angle_deg=float(heading[-1]),start_distance_m=float(walking[0]))
    for r,k in [(1.,'1m'),(.5,'0p5m'),(.25,'0p25m')]:
        zone=(walking<=r)&(heading<25)
        first=np.flatnonzero(zone)
        out['reach_'+k]=bool(len(first))
        out['success_'+k]=bool(stopped and zone[-1])
        out['first_hit_'+k]=int(first[0]) if len(first) else None
    out['entered_stop_zone']=out['reach_1m']
    out['success']=out['success_1m']
    return out

class StochasticGate:
    """Same per-episode Gaussian and action streams as the published PaperPolicy."""
    def __init__(self,model,goal,seed):
        self.model=model
        self.dev=next(model.parameters()).device
        self.gmu,self.gsd=model.encode(goal[:,None].expand(-1,4,-1))
        self.rs=[]; self.rg=[]; self.ra=[]
        for n in seed:
            s,g=np.random.SeedSequence(int(n)).spawn(2)
            self.rs.append(np.random.default_rng(s))
            self.rg.append(np.random.default_rng(g))
            self.ra.append(np.random.default_rng(int(n)))
    def act(self,mu,sd,goals,mask,lanes):
        def noise(r):
            return torch.as_tensor(np.stack([r[i].standard_normal(512,dtype=np.float32) for i in lanes]),device=self.dev)
        m=self.model
        scene,psi=m._scene_and_successor(mu+sd*noise(self.rs), self.gmu[goals]+self.gsd[goals]*noise(self.rg))
        logits=m.policy_head(m.policy_inputs(scene,psi))
        allowed=torch.as_tensor(mask,device=self.dev)
        probs=logits.masked_fill(~allowed,-1.e9).softmax(1)
        cum=probs.double().cumsum(1)
        cum=(cum/cum[:,-1:]).cpu().numpy()
        ran=np.array([self.ra[i].random() for i in lanes])
        a=(cum<=ran[:,None]).sum(1)
        assert mask[np.arange(len(a)),a].all()
        return a

@torch.inference_mode()
def rollout(model,features,poses,transitions,jobs,distance,method='actor',goal_features=None,known=(),max_steps=500):
    """One batch. Inputs and outputs use the caller's own integer state IDs."""
    if not jobs: return []
    assert method in ('sf','actor') and max_steps>0
    dev=next(model.parameters()).device
    ft=torch.as_tensor(np.asarray(features),device=dev,dtype=torch.float32)
    poses=np.asarray(poses)
    trans=np.asarray(transitions)
    ids=np.array([j['goal'] for j in jobs],dtype=int)
    groups,inv=np.unique(ids,return_inverse=True)
    target=ft[groups] if goal_features is None else torch.as_tensor(np.asarray(goal_features)[groups],device=dev,dtype=torch.float32)
    gate=StochasticGate(model,target,[j['seed'] for j in jobs])
    weights=model.encoder[0].weight.view(512,4,2048)
    # Factor the first affine layer into four per-frame matrix products.
    parts=torch.stack([F.linear(ft,weights[:,i,:]) for i in range(4)],0)
    slots=torch.arange(4,device=dev)
    def encode(h):
        idx=torch.as_tensor(h,device=dev)
        hidden=(parts[slots,idx].sum(dim=-2)+model.encoder[0].bias).relu()
        return model.encoder[2](hidden).chunk(2,dim=-1)
    omega=expected_omega(model.omega_head,gate.gmu,gate.gsd) if method=='sf' else None
    starts=np.array([j['start'] for j in jobs])
    hist=np.repeat(starts[:,None],4,axis=1)
    allow=np.ones((len(jobs),5),bool)
    traces=np.empty((len(jobs),max_steps+1),np.int32)
    traces[:,0]=starts
    acts=np.empty((len(jobs),max_steps),np.int8)
    durations=np.zeros(len(jobs),np.int32)
    live=np.arange(len(jobs))
    for t in range(max_steps):
        mu,sd=encode(hist[live])
        m=allow[live]
        gid=torch.as_tensor(inv[live],device=dev)
        a=gate.act(mu,sd,gid,m,live)
        if method=='sf':
            movers=np.flatnonzero(a!=4)
            for ib in range(0,len(movers),256):
                sel=movers[ib:ib+256]; ix=live[sel]
                nxt=trans[hist[ix,-1],:4]
                h=np.repeat(hist[ix,None,1:],4,axis=1)
                fmu,_=encode(np.concatenate([h,nxt[:,:,None]],axis=2).reshape(-1,4))
                g=torch.as_tensor(inv[ix],device=dev)
                _,psi=model._scene_and_successor(fmu,gate.gmu[g].repeat_interleave(4,dim=0))
                vals=(psi.double().reshape(-1,4,512)*omega[g,None,:]).sum(-1)
                a[sel]=vals.masked_fill(~torch.as_tensor(m[sel,:4],device=dev),-torch.inf).argmax(1).cpu().numpy()
        src=hist[live,-1]
        nxt=np.where(a==4,src,trans[src,np.minimum(a,3)])
        hit=(a<2)&(nxt==src)
        allow[live[(~hit)&(a!=4)]]=True
        allow[live[hit],a[hit]]=False
        hist[live,:-1]=hist[live,1:]
        hist[live,-1]=nxt
        traces[live,t+1]=nxt
        acts[live,t]=a
        durations[live]=t+1
        live=live[a!=4]
        if not len(live):break
    rows=[]
    for i,j in enumerate(jobs):
        n=durations[i]
        row=dict(**j,method=method,actions=acts[i,:n].tolist(),state_ids=traces[i,:n+1].tolist())
        row.update(score(row,poses,distance,known))
        rows.append(row)
    return rows

