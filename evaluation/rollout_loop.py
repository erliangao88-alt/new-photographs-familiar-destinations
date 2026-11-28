import json
import time
import numpy as np
import torch
from engine import PaperPolicy, yaw_delta,WINDOW_GOAL_POSE_INDICES
from successor import SuccessorPolicy
def run_batch(room, cache, model, jobs, nodes, out, method, batch_size):
    indices={n:i for i,n in enumerate(nodes)}
    targets=np.array([j['goal'] for j in jobs])
    gs=np.array([indices[n] for n in targets])
    starts=np.array([j['start'] for j in jobs])
    seeds=[j['seed'] for j in jobs]
    live=np.arange(len(jobs))
    room.reset(lanes=live,start_indices=starts,goal_indices=gs,seeds=seeds,render=False)
    unique,local=np.unique(targets,return_inverse=True)
    controller=PaperPolicy(model,cache.get(torch.as_tensor(unique))[:,None,:].expand(-1,4,-1),seeds)
    traces=[{'actions':[], 'poses_xzyaw':[], 'distances_m':[], 'collisions':0} for j in jobs]
    selector=SuccessorPolicy(model,room,cache,controller,batch_size) if method=="sf" else None
    cross = np.array([indices[j["cross_goal"]] for j in jobs]) if "cross_goal" in jobs[0] else None
    goal_yaw=room._anchors[targets,3]
    familiar=np.array(WINDOW_GOAL_POSE_INDICES,dtype=int)
    known_idx=np.array([indices[n] for n in familiar])
    def observe(ids):
        poses=room.pose_indices[ids].numpy()
        d=room._center_distance(poses,gs[ids])
        p=room.poses[torch.as_tensor(poses)].numpy()[:,[0,2,3]]
        dc = room._center_distance(poses,cross[ids]) if cross is not None else None
        for k,i in enumerate(ids):
            if dc is not None: traces[i].setdefault('cross_distances_m',[]).append(float(dc[k]))
            traces[i]['poses_xzyaw'].append(p[k].tolist())
            traces[i]['distances_m'].append(float(d[k]))
        return d,p,poses
    di,pi,_=observe(live)
    np.testing.assert_allclose(di,[j['start_distance_m'] for j in jobs],atol=1e-5,rtol=0)
    assert not np.any((di<=1)&(yaw_delta(pi[:,2],goal_yaw)<25))
    for step in range(1,501):
        ids=torch.from_numpy(live)
        a,_=controller.act(cache.get(room.history_pose_indices[ids]),torch.from_numpy(local[live]),room.allowed[ids],ids)
        if selector is not None: a=selector.act(a,ids,torch.from_numpy(local[live]))
        _,done,timeout,hit=room.step(a,lanes=ids)
        d,p,poseids=observe(live)
        actions=a.numpy()
        for k,i in enumerate(live):
            traces[i]['actions'].append(int(actions[k]))
            traces[i]['collisions']+=int(hit[k])
        ended=np.flatnonzero((done|timeout).numpy())
        if len(ended):
            near=room._center_distance(np.repeat(poseids[ended],len(familiar)),np.tile(known_idx,len(ended))).reshape(-1,len(familiar))
        for slot,k in enumerate(ended):
            i=live[k]; tr=traces[i]; j=jobs[i]
            points=np.array(tr['poses_xzyaw']); distances=np.array(tr['distances_m'])
            angles=yaw_delta(points[:,2],goal_yaw[i]); hits=np.flatnonzero((distances<=1)&(angles<25))
            exact=np.flatnonzero((np.linalg.norm(points[:,:2]-room._anchors[targets[i]][[0,2]],axis=1)<1e-5)&(angles<.001))
            assert np.all(np.abs(angles-25)>.5), 'Observed unexpected off-grid turning'
            t=int(hits[0]) if len(hits) else None
            stop=bool(done[k]); ok=bool(room.last_success[i])
            assert ok==(stop and distances[-1]<=1 and angles[-1]<=25)
            familiar_angles=yaw_delta(points[-1,2],room._anchors[familiar,3])
            row=dict(**j,method=method,steps=step,success=ok,timeout=bool(timeout[k]),stop=stop,entered_stop_zone=t is not None,
                     first_hit_step=t,first_hit_distance_m=float(distances[t]) if t is not None else None,
                     first_hit_angle_deg=float(angles[t]) if t is not None else None,
                     first_exact_step=int(exact[0]) if len(exact) else None,
                     final_distance_m=float(d[k]),final_angle_deg=float(angles[-1]),final_x=float(p[k,0]),
                     final_z=float(p[k,1]),final_yaw=float(p[k,2]),
                     final_train_zone_ids=familiar[(near[slot]<=1)&(familiar_angles<=25)].tolist(),
                     final_train_distances_m=near[slot].tolist(),final_train_angles_deg=familiar_angles.tolist(),
                     path_m=float(np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1).sum()),**tr)
            out.write((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf8'))
        out.flush()
        live=live[~(done|timeout).numpy()]
        if step%8==0 or (method=='sf' and len(room._pictures)>2200):
            room.begin_wave()
        if step%20==0 or not len(live): print(time.strftime('%H:%M:%S'),'step',step,'active',len(live),'cached',len(cache.cache),flush=True)
        if not len(live): break
    assert not len(live)
    room.begin_wave()


