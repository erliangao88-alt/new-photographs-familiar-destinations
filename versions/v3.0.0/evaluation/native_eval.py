"""Evaluate the actual 0.25m/15-degree LoCoBot deployment with fresh off-grid RGB."""
import argparse
from collections import OrderedDict
import gzip
import json
import time
import numpy as np
import torch
from prepare import HERE,ROOT,read,field_for,yaw
from grid_engine import load_model,StochasticGate,score_trace,expected_omega
from experiments.four_room.environment import SceneRoom
from vusfa.vision import FrozenResNet50

class Features:
    def __init__(self,room,vision,base):
        self.room,self.vision,self.base=room,vision,base
        self.dynamic=OrderedDict()
    def get(self,idx):
        a=np.asarray(idx)
        flat=a.flatten()
        missing=sorted(set(n for n in flat if n>=len(self.base) and n not in self.dynamic))
        for off in range(0,len(missing),24):
            group=missing[off:off+24]
            vals=self.vision(self.room._frames_at(group)).cpu().numpy()
            self.dynamic.update(zip(group,vals))
        array=np.empty((len(flat),2048),np.float32)
        mask=flat<len(self.base)
        array[mask]=self.base[flat[mask]]
        for i in np.flatnonzero(~mask):
            array[i]=self.dynamic[flat[i]]
        while len(self.dynamic)>20000:self.dynamic.popitem(last=False)
        return torch.as_tensor(array.reshape(*a.shape,2048),device='cuda')

@torch.inference_mode()
def evaluate(model,vis,scene,rec,jobs,method,ofile):
    nodes=sorted({j['goal'] for j in jobs}|{j['cross_goal'] for j in jobs if 'cross_goal' in j}|set(read(HERE/(scene+'.calibration.json'))['references']))
    ix={g:i for i,g in enumerate(nodes)}
    n=len(jobs)
    room=SceneRoom(rec['cardinal'],device='cpu',history_frames=1,lanes=n+(4*n if method=='sf' else 0),max_steps=500,goal_pose_indices=nodes,anchor_dir=rec['anchors'])
    room.route_field=field_for(scene,rec)
    try:
        field_dist=np.load(HERE/(scene+'.distances.npy'))
        room._base_distances={(i,j):float(field_dist[i,g//24]) for i in range(len(field_dist)) for j,g in enumerate(nodes)}
        ref=np.array(read(HERE/(scene+'.calibration.json'))['references'])
        p=room._anchors
        feat=Features(room,vis,np.load(HERE/(scene+'.features.npy'),mmap_mode='r'))
        seeds=[j['seed'] for j in jobs]
        targets=np.array([j['goal'] for j in jobs])
        gs=np.array([ix[g] for g in targets])
        starts=np.array([j['start'] for j in jobs])
        uniq,loc=np.unique(targets,return_inverse=True)
        gate=StochasticGate(model,feat.get(uniq),seeds)
        if method=='mean':
            # Diagnostic only: mean latent values, same masked categorical quantiles.
            gate.gsd.zero_()
        live=np.arange(n); room.reset(lanes=live,start_indices=starts,goal_indices=gs,seeds=seeds,render=False)
        traces=[dict(actions=[],poses_xzyaw=[],distances_m=[]) for _ in jobs]
        before=p[starts].copy()
        start_dist=room._center_distance(starts,gs)
        for i in live:
            traces[i]['poses_xzyaw'].append(before[i,[0,2,3]].tolist())
            traces[i]['distances_m'].append(float(start_dist[i]))
        omega=expected_omega(model.omega_head,gate.gmu,gate.gsd) if method=='sf' else None
        for t in range(500):
            hist=room.history_pose_indices[live]
            mu,sd=model.encode(feat.get(hist))
            allowed=room.allowed[live].numpy()
            prop=gate.act(mu,sd if method!="mean" else torch.zeros_like(sd),torch.as_tensor(loc[live],device='cuda'),allowed,live)
            if method=='sf':
                move=np.flatnonzero(prop!=4)
                if len(move):
                    real=live[move]
                    sh=np.arange(len(real)*4)+n
                    room.active[sh]=True; room.allowed[sh]=True;room.steps[sh]=0
                    for attr in ('goal_indices','pose_indices','history_pose_indices'):
                        table=getattr(room,attr);table[sh]=table[real].repeat_interleave(4,dim=0)
                    room.step(np.tile(np.arange(4),len(real)),lanes=sh)
                    sm,_=model.encode(feat.get(room.history_pose_indices[sh]))
                    gid=torch.as_tensor(loc[real],device='cuda')
                    _,psi=model._scene_and_successor(sm,gate.gmu[gid].repeat_interleave(4,dim=0))
                    vals=(psi.double().reshape(-1,4,512)*omega[gid,None,:]).sum(-1)
                    prop[move]=vals.masked_fill(~torch.as_tensor(allowed[move,:4],device='cuda'),-torch.inf).argmax(1).cpu().numpy()
                    room.active[sh]=False
            _,done,timeout,_=room.step(prop,lanes=live)
            posids=room.pose_indices[live].numpy(); poses=room._poses_at(posids)
            dist=room._center_distance(posids,gs[live])
            for k,i in enumerate(live):
                tr=traces[i]
                tr['actions'].append(int(prop[k]))
                tr['poses_xzyaw'].append(poses[k,[0,2,3]].tolist())
                tr['distances_m'].append(float(dist[k]))
                if done[k] or timeout[k]:
                    angles=yaw(np.array(tr['poses_xzyaw'])[:,2],p[targets[i],3])
                    meta=score_trace(np.array(tr['distances_m']),angles,tr['actions'])
                    assert meta['success']==bool(room.last_success[i])
                    d=room._center_distance(np.repeat(posids[k],len(ref)),[ix[g] for g in ref])
                    a=yaw(poses[k,3],p[ref,3])
                    extra={}
                    if 'cross_goal' in jobs[i]:
                        cg=jobs[i]['cross_goal']
                        dc=room._center_distance([posids[k]],[ix[cg]])[0]
                        extra['cross_stop']=bool(done[k] and dc<=1 and yaw(poses[k,3],p[cg,3])<25)
                    row={**jobs[i],**meta,**tr,**extra,'method':method,'final_train_zone_ids':ref[(d<=1)&(a<25)].tolist(),
                         'final_train_distances_m':d.tolist(),'final_train_angles_deg':a.tolist(),'final_pose':poses[k].tolist(),
                         'start_train_distances_m':field_dist[starts[i]//24,ref//24].tolist()}
                    ofile.write(json.dumps(row,separators=(',',':'))+'\n')
            live=live[~(done|timeout).numpy()]
            if t%4==0:room.begin_wave()
            if t%20==0 or not len(live):
                ofile.flush();print(time.strftime('%H:%M:%S'),scene,method,'step',t+1,'active',len(live),'batch',n,flush=True)
            if not len(live):break
    finally:
        room.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--scene',nargs='*')
    ap.add_argument('--method',choices=['actor','sf','mean'],default='actor')
    ap.add_argument('--batch',type=int,default=104)
    ap.add_argument('--sf-trials',type=int,default=10)
    args=ap.parse_args()
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False
    model=load_model()
    cfg=read(ROOT/'experiments/four_room_single/config.json')
    vis=FrozenResNet50(cfg['vision_weights'],device='cuda')
    for scene,rec in read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms'].items():
        if args.scene and scene not in args.scene:continue
        jobs=read(HERE/(scene+'.native.jobs.json'))
        if args.method=='mean':jobs=[j for j in jobs if j['experiment']=='known']
        if args.method=='sf':
            jobs=[j for j in jobs if j['experiment']!='known' and j['trial']<args.sf_trials]
        out=HERE/(scene+'.native.'+args.method+'.jsonl')
        key=lambda j:(j['experiment'],j['goal'],j['trial'])
        seen=set()
        if out.exists():
            with out.open('r',encoding='utf8') as old:
                seen={key(json.loads(line)) for line in old if line.strip()}
        jobs=[j for j in jobs if key(j) not in seen]
        with out.open('a',encoding='utf8') as dest:
            for off in range(0,len(jobs),args.batch):
                evaluate(model,vis,scene,rec,jobs[off:off+args.batch],args.method,dest)


