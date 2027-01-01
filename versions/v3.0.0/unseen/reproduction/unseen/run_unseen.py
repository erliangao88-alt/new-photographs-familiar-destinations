"""Run frozen cardinal Actor audits and physics-backed 15-degree Actor trajectories."""
import argparse
import gzip
import json
import os
import time
import numpy as np
import torch
from prepare_unseen import HERE,ROOT,OLD,SCENES,read,route_field,cardinal_distance
from grid_engine import load_model,rollout,StochasticGate,score_trace,yaw
from vusfa.env.fine_native import NativeFineService
from vusfa.vision import FrozenResNet50

def key(row):
    return (*(round(float(v),5) for v in row[:3]),int(round(float(row[3])/15.))%24)

def cardinal(model,scene,jobs,stream):
    with np.load(HERE/(scene+".graph.npz")) as f: p=f['poses']; trans=f['transitions']
    feat=np.load(HERE/(scene+".features.npy"))
    d=cardinal_distance(scene,{"cardinal":HERE/(scene+".graph.npz")})
    dist=lambda current,target:d[np.asarray(current)//4,np.asarray(target)//4]
    for off in range(0,len(jobs),768):
        rows=rollout(model,feat,p,trans,jobs[off:off+768],dist)
        for row in rows:
            stream.write(json.dumps(row,separators=(',',':'))+'\n')
        stream.flush()

@torch.inference_mode()
def native(model,vision,scene,jobs,stream):
    with np.load(HERE/(scene+".graph.npz")) as f: cardinal_poses=f["poses"]
    cardinal_features=np.load(HERE/(scene+".features.npy"))
    field=route_field(scene)
    service=NativeFineService(scene)
    cache={key(p):v for p,v in zip(cardinal_poses,cardinal_features)}
    moves={}
    seeds=[j["seed"] for j in jobs]
    goals=np.array([j["goal"] for j in jobs])
    startposes=cardinal_poses[[j["start"] for j in jobs]].copy()
    startposes[:,3]=[j["heading"] for j in jobs]
    live=np.arange(len(jobs)); target_ids,inv=np.unique(goals,return_inverse=True)
    gate=StochasticGate(model,torch.as_tensor(cardinal_features[target_ids],device="cuda"),seeds)
    current=startposes.copy()
    paths=[[p.copy()] for p in current]; actions=[[] for _ in current]
    allowed=np.ones((len(jobs),5),bool)

    def cache_frames(poses,frames):
        for off in range(0,len(poses),24):
            batch=vision(frames[off:off+24]).cpu().numpy()
            for pose,value in zip(poses[off:off+24],batch):
                cache[key(pose)]=value.copy()
    def observations(poses):
        missing={key(p):p for p in poses if key(p) not in cache}
        if missing:
            requested=np.asarray(list(missing.values()))
            actual,frames=service.render_many(requested)
            cache_frames(requested,frames)
        return torch.as_tensor(np.stack([cache[key(p)] for p in poses]),device="cuda")

    try:
        h=observations(current)[:,None,:]
        for t in range(500):
            mu,sd=model.encode(h[live])
            a=gate.act(mu,sd,torch.as_tensor(inv[live],device="cuda"),allowed[live],live)
            missing={}
            for lane,act in zip(live,a):
                k=(key(current[lane]),int(act))
                if act<2 and k not in moves:missing[k]=current[lane].copy()
            if missing:
                keys=list(missing)
                actual,blocked,frames,_=service.step_many(np.asarray(list(missing.values())),np.array([k[1] for k in keys]))
                newly={}
                for k,p,b,frame in zip(keys,actual,blocked,frames):
                    moves[k]=(p.copy(),b)
                    if not b and key(p) not in cache:newly[key(p)]=(p,frame)
                if newly:
                    pv,bv=zip(*newly.values())
                    cache_frames(pv,np.asarray(bv))
            for lane,act in zip(live,a):
                if act<2:
                    new,blocked=moves[key(current[lane]),int(act)]
                    if blocked:allowed[lane,act]=False
                    else:current[lane]=new; allowed[lane]=True
                elif act<4:
                    current[lane,3]=(round(current[lane,3]/15.)*15 + (15 if act==3 else -15))%360
                    allowed[lane]=True
                actions[lane].append(int(act)); paths[lane].append(current[lane].copy())
                if act==4 or t==499:
                    poses=np.array(paths[lane]); target=cardinal_poses[goals[lane]]
                    uniq,index=np.unique(poses[:,:3],axis=0,return_inverse=True)
                    distinct=np.column_stack([uniq,np.zeros(len(uniq))])
                    meters=field.many(distinct,np.broadcast_to(target,distinct.shape))[index]
                    heading=yaw(poses[:,3],target[3])
                    row={**jobs[lane],"method":"actor",**score_trace(meters,heading,actions[lane]),
                        "actions":actions[lane],"poses_xzyaw":poses[:,[0,2,3]].tolist(),"distances_m":meters.tolist(),
                        "final_pose":poses[-1].tolist(),"path_m":float(np.linalg.norm(np.diff(poses[:,[0,2]],axis=0),axis=1).sum())}
                    assert abs(meters[0]-jobs[lane]["planned_distance_m"])<.001
                    stream.write(json.dumps(row,separators=(',',':'))+'\n')
            live=live[a!=4]
            if t%20==0 or not len(live):
                stream.flush()
                print(time.strftime("%H:%M:%S"),scene,t+1,"active",len(live),"of",len(jobs),flush=True)
            if not len(live):break
            h[live]=observations(current[live])[:,None,:]
        # Acquire display-only images after all outcomes are fixed.
        # Inference always uses the verified cardinal features, not these copies.
        preview=HERE/'previews'/scene
        preview.mkdir(exist_ok=True,parents=True)
        from PIL import Image
        import hashlib
        for start in range(0,len(target_ids),16):
            ids=target_ids[start:start+16]
            actual,frames=service.render_many(cardinal_poses[ids])
            assert np.max(abs(actual[:,:3]-cardinal_poses[ids,:3]))<.001
            for g,frame in zip(ids,frames):
                Image.fromarray(frame).save(preview/(str(g)+'.png'))
    finally:service.close()

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("protocol",choices=["native","fullnative","cardinal"]);ap.add_argument("scene",nargs="*");args=ap.parse_args()
    torch.set_num_threads(2)
    model=load_model()
    if args.protocol=="fullnative":
        torch.backends.cudnn.allow_tf32=False
    vision=FrozenResNet50(read(ROOT/"experiments/four_room_single/config.json")["vision_weights"],device="cuda") if args.protocol!="cardinal" else None
    for scene in args.scene or SCENES:
        jobfile=HERE/(scene+"."+args.protocol+".jobs.json")
        while not jobfile.exists():time.sleep(2)
        plan=read(jobfile)
        out=HERE/(scene+"."+args.protocol+".jsonl")
        if out.exists():
            key_job=lambda j:(j.get("arm"),j["goal"],j["trial"])
            done={key_job(j) for j in (json.loads(l) for l in out.read_text().splitlines())}
            plan=[j for j in plan if key_job(j) not in done]
        if plan:
            with out.open("a",encoding="utf8") as stream:
                if vision is None: cardinal(model,scene,plan,stream)
                else:native(model,vision,scene,plan,stream)
        print("done",scene,args.protocol,flush=True)
