"""Paired stochastic Actor, original 15-degree FineRoom dynamics, on-demand native albedo RGB."""
from pathlib import Path
import sys, os, json, argparse, time
import numpy as np
import torch
import shapely, h5py
sys.path.insert(0,str(Path(os.getenv('VUSFA_THOR_ROOT','C:/Users/Public/Robotics/AI2THOR'))/'.venv/Lib/site-packages'))
from capture import SAMPLES
from native import H,P,RECORDS,make,checked,teleport,pose
sys.path.insert(0,str(H.parent/'evaluation'))
from grid_engine import load_model,StochasticGate,score_trace,yaw
from prepare import field_for
from vusfa.env.fine_env import FineRoom
from vusfa.env.nativebridge.fine_worker import NativeFineTask
from vusfa.vision import FrozenResNet50
E=H.parent/'evaluation'
def read(p):return json.loads(p.read_bytes())
class Service:
    def __init__(self,c,scene,field):
        self.c=c; self.field=field
        t=self.task=NativeFineTask()
        t.episode.profile='locobot'
        t.episode.scene=scene; t.episode.controller=c; t.episode.layout={}
        t.episode.check_layout(c.last_event)
    def distances_many(self,p,g):return self.field.many(p,g)
    def render_many(self,p):
        rows=[teleport(self.c,row) for row in p]
        return np.asarray([pose(e) for e in rows]),np.stack([e.frame for e in rows])
    def step_many(self,p,a):
        meta,raw=self.task.batch(dict(op='step',poses=p.tolist(),actions=a.tolist(),scene=self.task.episode.scene,exe='private'))
        return np.array(meta['poses'],dtype=np.float32),np.array(meta['blocked']),np.frombuffer(raw,dtype=np.uint8).reshape(-1,224,224,3),None
@torch.inference_mode()
def evaluate(m,v,scene,cond,lo,hi):
    path=H/'native_verified'/f'{scene}.native.{cond}.{lo}-{hi}.jsonl'
    read_done={}
    if path.exists():
        for line in path.read_text().splitlines():
            row=json.loads(line);read_done[(row['condition'],row['trial'])]=row
    record=RECORDS[scene]
    local,target,bg=SAMPLES[scene]
    goal=record['goal_pose_indices'][local]
    ref=read(E/(scene+'.calibration.json'))['references']
    jobs=[j for j in read(E/(scene+'.native.jobs.json')) if j['experiment']=='known' and j['goal']==goal and lo<=j['trial']<hi]
    assert len(jobs)==hi-lo and len(ref) in (4,5) and goal in ref
    modes=[cond] if cond!='target' else ['target','stale']
    todo=[{**j,'condition':mode} for mode in modes for j in jobs if (mode,j['trial']) not in read_done]
    if not todo:return
    c=make(scene)
    room=None
    try:
        serv=Service(c,scene,field_for(scene,record))
        room=FineRoom(record['cardinal'],device='cpu',lanes=len(todo),history_frames=1,max_steps=500,goal_pose_indices=ref,anchor_dir=record['anchors'],service=serv)
        p=room._anchors
        orig=teleport(c,p[goal]).frame.copy()
        if cond!='original':
            checked(c,'SetStudyAlbedo',objectId=target if cond=='target' else bg,r=.05,g=.65,b=.8)
        updated=teleport(c,p[goal]).frame.copy()
        if cond!='original':assert np.abs(updated.astype(float)-orig).mean()>.02
        gallery=Path(os.getenv('VUSFA_ALBEDO_GALLERY', H))
        for tag,pixels in [('original',orig),(cond,updated)]:
            refimage=np.load(gallery/f'{scene}.{tag}.rgb.npy',mmap_mode='r')[goal//6]
            err=np.abs(refimage.astype('int16')-pixels).mean()
            print('Goal image check',scene,cond,lo,hi,tag,round(float(err),6),flush=True)
            assert err<.5, (scene,tag,err)
        photos=v(np.stack([updated,orig]))
        gs=np.array([t['condition']=='stale' for t in todo],dtype=int)
        n=len(todo)
        seeds=[x['seed'] for x in todo]
        starts=np.array([x['start'] for x in todo])
        gate=StochasticGate(m,photos,seeds)
        dg=np.load(E/(scene+'.distances.npy'))
        room._base_distances={(i,j):float(dg[i,g//24]) for i in range(len(dg)) for j,g in enumerate(ref)}
        room.reset(start_indices=starts,goal_indices=np.repeat(ref.index(goal),n),seeds=seeds,render=False)
        cache={}
        def features(hist):
            nodes=np.unique(hist)
            need=[int(k) for k in nodes if k not in cache]
            for i in range(0,len(need),24):
                ids=need[i:i+24];base=[k for k in ids if k<len(p)]; dyn=[k for k in ids if k>=len(p)]
                ims=[]
                if base:ims.extend(serv.render_many(room._poses_at(base))[1])
                if dyn:ims.extend(room._pictures[k] for k in dyn)
                cache.update(zip(base+dyn,v(np.stack(ims)).cpu().numpy()))
            return torch.as_tensor(np.stack([cache[x] for x in hist.flatten()]).reshape(*hist.shape,2048),device='cuda')
        live=np.arange(n); traj=[{'actions':[],'poses_xzyaw':[p[s,[0,2,3]].tolist()],'distances_m':[float(dg[s//24,goal//24])]} for s in starts]
        with path.open('a',encoding='utf8') as out:
            for step in range(1,501):
                hist=room.history_pose_indices[live].numpy()
                mu,sd=m.encode(features(hist))
                a=gate.act(mu,sd,torch.as_tensor(gs[live],device='cuda'),room.allowed[live].numpy(),live)
                _,done,timeout,_=room.step(a,lanes=live)
                ids=room.pose_indices[live].numpy()
                pos=room._poses_at(ids)
                d=room._center_distance(ids,np.full(len(ids),ref.index(goal)))
                for k,l in enumerate(live):
                    tr=traj[l]; tr['actions'].append(int(a[k]));tr['poses_xzyaw'].append(pos[k,[0,2,3]].tolist());tr['distances_m'].append(float(d[k]))
                    if done[k] or timeout[k]:
                        r=score_trace(np.array(tr['distances_m']),yaw(np.array(tr['poses_xzyaw'])[:,2],p[goal,3]),tr['actions'])
                        assert r['success']==bool(room.last_success[l])
                        dref=room._center_distance(np.repeat(ids[k],len(ref)),np.arange(len(ref)))
                        zone=(dref<=1)&(yaw(pos[k,3],p[ref,3])<25)
                        result={**todo[l],**r,**tr,'experiment':'appearance','method':'actor','final_train_zone_ids':np.asarray(ref)[zone].tolist(),'final_pose':pos[k].tolist()}
                        out.write(json.dumps(result,separators=(',',':'))+'\n')
                out.flush()
                live=live[~(done|timeout).numpy()]
                if step%25==0 or not len(live):
                    print(time.strftime('%H:%M:%S'),scene,cond,lo,hi,step,len(live),'features',len(cache),flush=True)
                if not len(live):break
                if step%4==0:room.begin_wave()
    finally:
        if room:room.close()
        c.stop()
if __name__=='__main__':
    (H/'native_verified').mkdir(exist_ok=True);ap=argparse.ArgumentParser();ap.add_argument('scenes',nargs='+');ap.add_argument('--lo',type=int,default=0);ap.add_argument('--hi',type=int,default=50);args=ap.parse_args()
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False
    model=load_model();vis=FrozenResNet50(P/'assets/vision/candidate_keras_v02_notop.h5',device='cuda')
    for lo,hi in [(0,10),(10,50)]:
        lo=max(args.lo,lo);hi=min(args.hi,hi)
        if lo>=hi:continue
        for scene in args.scenes:
            for cond in ['original','target','background']:
                evaluate(model,vis,scene,cond,lo,hi)


