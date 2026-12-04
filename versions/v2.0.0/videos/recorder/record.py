"""Record real egocentric camera frames from the frozen four-room Actor."""
import hashlib
import json
import os
from contextlib import closing
from pathlib import Path
import sys
from types import FunctionType
import zlib

os.environ.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2")
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import numpy as np
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
OUT=Path(__file__).resolve().parent
ROOT=Path(os.environ["VUSFA_ROOT"])
sys.path.insert(0,str(ROOT))
from experiments.four_room.environment import make_room, SCENES, ASSET_ROOT, read_catalog
from vusfa.env import fine_native
from vusfa.env.nativebridge import thor_env
from vusfa.model import VUSFAModel
from vusfa.rollout import FrozenFeatureCache
from paper_policy import PaperPolicy
from vusfa.vision import FrozenResNet50

ROUTES=OUT/"routes"
ROUND=json.loads((OUT/"freeze.json").read_bytes())["round"]
GROUP=8
CONTINUOUS=os.getenv("VUSFA_CONTINUOUS_STARTS")=="1"

def trail_report(**data):
    with (OUT/"attempts.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(data)+"\n")

def save_route(room, rank, goal, seed, actions, nodes, poses, dist, store):
    global_id=rank*5+goal
    prefix=ROUTES/f"goal_{global_id:02d}"
    goal_node=int(room.goal_pose_indices[goal])
    gp=room._anchors[goal_node]
    poses=np.asarray(poses,np.float32)
    yaw=np.abs((poses[:,3]-gp[3]+180)%360-180)
    walked=float(np.linalg.norm(np.diff(poses[:,[0,2]],axis=0),axis=1).sum())
    euclid=float(np.linalg.norm(poses[0,[0,2]]-gp[[0,2]]))
    assert len(nodes)==len(actions)+1==len(poses)==len(dist) and actions[-1]==4
    assert all(a!=4 for a in actions[:-1]) and dist[0]>=3 and dist[-1]<=1 and yaw[-1]<=25
    rgb=np.empty((len(nodes),224,224,3),np.uint8)
    for i,n in enumerate(nodes):
        rgb[i]=room._images[n] if n<len(room._anchors) else np.frombuffer(zlib.decompress(store[n]),np.uint8).reshape(224,224,3)
    summary=dict(goal_index=global_id,local_goal_index=goal,scene=room.scene,seed=seed,
                 goal_label=read_catalog()[room.scene]["labels"][goal],start_node=int(nodes[0]),goal_node=goal_node,
                 start_euclidean_m=euclid,start_distance_m=float(dist[0]),end_distance_m=float(dist[-1]),
                 end_heading_error_deg=float(yaw[-1]),walked_m=walked,steps=len(actions),terminal="successful_STOP",
                 checkpoint_round=ROUND,frames=len(rgb),
                 start_protocol="native_checked_continuous" if CONTINUOUS else "standard_uniform_reset_pool")
    with prefix.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,rgb=rgb,actions=np.asarray(actions,np.uint8),poses=poses,
                    goal_rgb=room._images[goal_node],distance_m=np.asarray(dist),heading_error_deg=yaw,
                    goal_pose=gp,node_ids=np.asarray(nodes,np.int64),**summary)
    prefix.with_suffix(".json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    prefix.with_suffix(".tmp").replace(prefix.with_suffix(".npz"))
    print("recorded",json.dumps(summary),flush=True)

def qualify_continuous(room, rank, goal):
    gid=5*rank+goal
    rec=json.loads((OUT/"fine_grid_exceptions.json").read_bytes())[str(gid)]
    potential=[row["xyz"] for row in rec["candidates"] if row["geodesic_m"]>3]
    if gid==12:
        actuals=json.loads((OUT/"observed_exception_starts.json").read_bytes())["by_goal"]["12"]["poses"]
        potential=[row["actual_pose"][:3] for row in actuals if row["euclidean_m"]>3 and row["geodesic_m"]>3][:12]+potential[:4]
    if gid==17:
        y=rec["candidates"][0]["xyz"][1]
        potential=[[x,y,z] for x in np.linspace(.353,.36245,8).tolist()
                   for z in np.linspace(3.553,3.56245,8).tolist()]
    goal_pose=room._anchors[room.goal_pose_indices[goal]]
    validated=[]
    for xyz in potential:
        yaws=range(0,360,15) if gid==17 else (0.,90.,180.,270.)
        poses=np.array([xyz+[yaw] for yaw in yaws],dtype=np.float32)
        repeats=len(poses)
        ds=room.route_field.many(poses, np.tile(goal_pose,(repeats,1)))
        if np.min(ds)<=3:continue
        try:
            actual,_=room.service.render_many(poses)
            np.testing.assert_allclose(actual,poses,rtol=0,atol=0.001)
            dist=room.route_field.many(actual,np.tile(goal_pose,(repeats,1)))
            if min(dist)<=3:continue
            after,blocked,_,_=room.service.step_many(actual,np.zeros(repeats,dtype=np.int64))
            move=np.linalg.norm((after-actual)[:,[0,2]],axis=1)
            trail_report(scene=room.scene,goal_index=gid,result="native_move_check",requested=xyz,
                         actual=actual[0].tolist(),distance_m=float(min(dist)),
                         tested_yaws=list(yaws),unblocked_yaws=actual[~blocked,3].tolist(),
                         max_move_m=float(move.max()))
            if not np.any((~blocked)&(move>0.248)&(move<.252)):continue
            validated.append(actual[0,:3].copy())
        except RuntimeError as e:
            trail_report(scene=room.scene,goal_index=gid,xyz=xyz,result="native_position_rejected",reason=str(e)[:250])
    trail_report(scene=room.scene,goal_index=gid,result="native_position_qualification",accepted=[x.tolist() for x in validated])
    return validated

@torch.inference_mode()
def run_room(room,rank,cfg,model,vision):
    table=np.load(ASSET_ROOT/f"{room.scene}.distances.npy",allow_pickle=False)
    choices={}
    for g in range(5):
        global_id=5*rank+g
        if global_id==7 or (ROUTES/f"goal_{global_id:02d}.npz").exists():
            continue
        if CONTINUOUS:
            if global_id in (12,17):
                qualified=qualify_continuous(room,rank,g)
                if qualified:choices[g]=np.array(qualified)
            continue
        eligible=np.asarray(room._eligible[g])
        pos=room._anchors[eligible*24]
        gp=room._anchors[room.goal_pose_indices[g]]
        euc=np.linalg.norm(pos[:,[0,2]]-gp[[0,2]],axis=1)
        native=table[eligible,g]>=3
        cells=eligible[(table[eligible,g]>=3.5)&(euc>=3)]
        if not len(cells): cells=eligible[table[eligible,g]>=3.5]
        if not len(cells): cells=eligible[native&(euc>=3)]
        if not len(cells): cells=eligible[native]
        if not len(cells):
            trail_report(scene=room.scene,goal_index=global_id,result="no_standard_start_over_3m",
                         max_distance_m=float(table[eligible,g].max()),max_euclidean_m=float(euc.max()))
        else:
            choices[g]=cells
    if not choices: return
    cache=FrozenFeatureCache(room,vision,16,8192)
    goal_features=cache.get(room.goal_pose_indices)[:,None].expand(-1,4,-1)
    # Every lane starts initialized, including unused lanes that begin_wave may inspect.
    room.reset(goal_indices=[0]*len(room.active),render=False)
    for wave in range(15):
        if not choices: return
        print(room.scene,"wave",wave+1,"pending",list(choices),flush=True)
        rng=np.random.default_rng(2026120400+rank*100+wave)
        goals=[]; starts=[]; seeds=[]
        for g,cells in choices.items():
            for c in rng.choice(len(cells),GROUP,replace=len(cells)<GROUP):
                heading=int(rng.integers(24))
                if CONTINUOUS:
                    requested=np.array([[*cells[c],heading*15.]])
                    actual,pic=room.service.render_many(requested)
                    np.testing.assert_allclose(actual,requested,rtol=0,atol=.001)
                    node=room._register(actual[0])
                    assert node>=len(room._anchors)
                    room._pictures[node]=pic[0].copy()
                else: node=int(24*cells[c]+heading)
                goals.append(g);starts.append(node);seeds.append(int(rng.integers(2**31)))
        n=len(goals); goal_arr=np.asarray(goals)
        ids=torch.arange(n)
        room.active[:]=False
        if CONTINUOUS:
            # Run the normal reset to initialize goal, seed, step budget and masks;
            # seed the four-frame camera history at the explicitly verified physical pose.
            room.reset(lanes=ids,goal_indices=goals,seeds=seeds,render=False)
            placed=torch.tensor(starts,dtype=torch.long)
            room.pose_indices[ids]=placed
            room.history_pose_indices[ids]=placed[:,None]
        else:
            room.reset(lanes=ids,start_indices=starts,goal_indices=goals,seeds=seeds,render=False)
        # Random uniforms per trajectory prevent stopping the other trials for a solved goal
        # from changing the action sampling stream in the still active trials.
        policy=PaperPolicy(model,goal_features,seeds)
        poses=[[p] for p in room._poses_at(starts)]
        distances=[[d] for d in room._center_distance(starts,goals)]
        actions=[[] for _ in range(n)]
        nodes=[[j] for j in starts]; store={j:zlib.compress(room._pictures[j].tobytes(),1)
                                            for j in set(starts) if j>=len(room._anchors)}
        for t in range(room.max_steps):
            ids=torch.where(room.active)[0]
            if not len(ids):break
            ix=ids.numpy()
            states=cache.get(room.history_pose_indices[ids])
            acts,_=policy.act(states,torch.as_tensor(goal_arr[ix]),room.allowed[ids],ids)
            acts=acts.numpy()
            _,end,limit,_=room.step(torch.from_numpy(acts),lanes=ids)
            after=room.pose_indices[ids].numpy()
            next_pose=room._poses_at(after)
            ds=room._center_distance(after,goal_arr[ix])
            for j,lane in enumerate(ix):
                g=goals[lane];node=int(after[j])
                if g not in choices:
                    continue
                if node>=len(room._anchors) and node not in store:
                    store[node]=zlib.compress(room._pictures[node].tobytes(),1)
                actions[lane].append(int(acts[j])); nodes[lane].append(node)
                poses[lane].append(next_pose[j]);distances[lane].append(ds[j])
                if end[j] or limit[j]:
                    ok=bool(end[j] and room.last_success[lane])
                    trail_report(scene=room.scene,goal_index=rank*5+g,seed=seeds[lane],length=t+1,
                                 start_node=starts[lane],start_distance_m=float(distances[lane][0]),
                                 result="success" if ok else "timeout" if limit[j] else "wrong_STOP")
                    if ok:
                        save_route(room,rank,g,seeds[lane],actions[lane],nodes[lane],poses[lane],distances[lane],store)
                        del choices[g]
            for finished in set(goals)-choices.keys():
                room.active[torch.from_numpy(np.flatnonzero(goal_arr==finished))]=False
            if (t+1)%8==0:room.begin_wave()
            if (t+1)%64==0:
                print(room.scene,"step",t+1,"active",int(room.active.sum()),flush=True)
    if choices:print("unresolved after 120 draws per goal",room.scene,list(choices),flush=True)

def main():
    ROUTES.mkdir(exist_ok=True)
    s=torch.load(Path(os.environ["VUSFA_MODEL"]),mmap=True,weights_only=True,map_location="cpu")
    assert s["round"]==ROUND
    cfg=s["config"]; model=VUSFAModel(cfg).eval()
    model.load_state_dict(s["model"]);vision=FrozenResNet50(Path(os.environ.get("VUSFA_VISION_WEIGHTS", cfg["vision_weights"]))).eval()
    fn=thor_env.ThorImageGoalEnv._start
    thor_env.ThorImageGoalEnv._start=FunctionType(fn.__code__,dict(fn.__globals__,HERE=OUT),fn.__name__,fn.__defaults__,fn.__closure__)
    fine_native._Transport._worker_payload=lambda x:[str(x.worker_python),"-u","-B",str(OUT/"isolated_renderer.py")]
    with closing(fine_native.NativeFineService(SCENES[0])):
        for rank,scene in enumerate(SCENES):
            if CONTINUOUS and rank<2:continue
            with closing(make_room(dict(cfg,lanes_per_room=5*GROUP,native_player_slots=1,max_episode_steps=500),"cpu",scene)) as room:
                run_room(room,rank,cfg,model,vision)
    print("done",len(list(ROUTES.glob("*.npz"))),flush=True)

if __name__=="__main__":
    main()
