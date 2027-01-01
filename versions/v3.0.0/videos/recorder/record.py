"""Record native one-frame Actor successes or replay a registered successful trajectory.

Run from a writable directory. See the video README for inputs. Only supplemental
demonstrations are sampled here. None enters the quantitative audit.
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
from contextlib import closing
from pathlib import Path
from types import FunctionType

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
import numpy as np
import shapely
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["VUSFA_ROOT"]).resolve()
EVAL = Path(os.environ.get("VUSFA_EVAL", HERE.parent / "evaluation19")).resolve()
sys.path[:0] = [str(EVAL), str(ROOT)]
from grid_engine import StochasticGate, load_model, score_trace
from experiments.four_room.environment import SceneRoom
from vusfa.env.fine_distance_field import CollisionField
from vusfa.env import fine_native
from vusfa.env.nativebridge import thor_env
from vusfa.vision import FrozenResNet50
from vusfa.rollout import FrozenFeatureCache

ASSET = ROOT / "experiments/four_room_single/assets"
ROUTES = HERE / 'routes'
CFG = json.loads((ASSET.parent / 'config.json').read_bytes())
CAT = json.loads((ASSET / 'catalog.json').read_bytes())
FREEZE = json.loads((HERE / 'freeze.json').read_bytes())
MODEL = Path(os.environ.get('VUSFA_CHECKPOINT', HERE.parent / 'model.pt'))
assert FREEZE['round'] == 2500 and FREEZE['history_frames'] == CFG['history_frames'] == 1
assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == FREEZE['model_sha256']
assert len(CAT['room_order']) == 4 and len(FREEZE['evaluation_reference_indices']) == 19
torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def write_json(f, obj):
    tmp = f.with_suffix('.write')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    tmp.replace(f)


def wire_player():
    # Keep the training project immutable. The simulator runs in its private desktop.
    fn = thor_env.ThorImageGoalEnv._start
    thor_env.ThorImageGoalEnv._start = FunctionType(
        fn.__code__, dict(fn.__globals__, HERE=HERE), fn.__name__, fn.__defaults__, fn.__closure__)
    fine_native._Transport._worker_payload = lambda x: [
        str(x.worker_python), "-u", "-B", str(HERE / "isolated_renderer.py")]


def open_scene(scene, lanes):
    rec = CAT['rooms'][scene]
    anchor = Path(rec['anchors'])
    room = SceneRoom(rec['cardinal'], device='cpu', history_frames=1, lanes=lanes,
                     max_steps=500, goal_pose_indices=rec['goal_pose_indices'], anchor_dir=anchor)
    f = anchor / (scene + '.field.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest() == rec['field_sha256']
    with np.load(f) as v:
        room.route_field = CollisionField(shapely.from_wkb(v['boundary'].tobytes()),
            v['vertices'], v['graph'], v['origin'], float(v['spacing']))
    tab = ASSET / (scene + '.distances.npy')
    assert hashlib.sha256(tab.read_bytes()).hexdigest() == rec['distance_sha256']
    table = np.load(tab)
    room._base_distances = {(i, g):float(x) for (i,g),x in np.ndenumerate(table)}
    return room


def load_registered(scene, node):
    path = EVAL / (scene + '.native.actor.jsonl')
    data = path.read_bytes() if path.is_file() else gzip.decompress(path.with_suffix('.jsonl.gz').read_bytes())
    rows = [json.loads(s) for s in data.splitlines() if s.endswith(b'}')]
    rows = [r for r in rows if r['experiment']=='known' and r['goal']==node]
    assert sorted(r['trial'] for r in rows) == list(range(50)), (scene, node, len(rows))
    for r in rows:
        assert r['scene']==scene and r['protocol']=='native' and r['method']=='actor'
    return sorted([r for r in rows if r['success']], key=lambda r: (-r['start_distance_m'], r['steps']))


def summarize(scene, local, job, poses, dist, acts, target, maximum):
    heading = np.abs((poses[:,3]-target[3]+180.)%360.-180.)
    scores = score_trace(np.array(dist), heading, acts)
    walk = np.linalg.norm(np.diff(poses[:,[0,2]], axis=0), axis=1)
    return dict(goal_index=CAT['room_order'].index(scene)*5+local, local_goal_index=local, scene=scene,
        goal_label=CAT['rooms'][scene]['labels'][local], start_node=job['start'], seed=job['seed'],
        goal_node=CAT['rooms'][scene]['goal_pose_indices'][local],
        start_distance_m=float(dist[0]), end_distance_m=float(dist[-1]),
        start_euclidean_m=float(np.linalg.norm(poses[0,[0,2]]-target[[0,2]])),
        maximum_standard_distance_m=float(maximum), walked_m=float(walk.sum()),
        translations=int((walk>.001).sum()), end_heading_error_deg=float(heading[-1]),
        steps=len(acts), frames=len(acts)+1, checkpoint_round=FREEZE['round'],
        model_sha256=FREEZE['model_sha256'], source=job['source'], trial=job['trial'],
        terminal='successful_STOP' if scores['success'] else 'timeout' if scores['timeout'] else 'incorrect_STOP',
        first_arrival=scores['first_hit_1m'])


def save(t, camera, target, goal_rgb, name):
    p = ROUTES / (name+'.npz')
    np.savez_compressed(p, rgb=camera, poses=t['poses'], actions=np.asarray(t['actions'],np.uint8),
        distance_m=t['distances_m'], node_ids=t['nodes'], goal_rgb=goal_rgb, goal_pose=target,
        heading_error_deg=np.abs((t['poses'][:,3]-target[3]+180.)%360.-180.))
    write_json(ROUTES / (name+'.json'), t['summary'])
    print('saved', name, t['summary'], flush=True)


@torch.inference_mode()
def walk(room, model, cache, jobs, local, maximum, replay=False):
    n = len(jobs)
    goals = np.full(n,local,dtype=int)
    starts = np.array([j['start'] for j in jobs])
    seeds = [j['seed'] for j in jobs]
    target_ix = int(room.goal_pose_indices[local])
    target_pose = room._anchors[target_ix].copy()
    gate = StochasticGate(model, cache.get(room.goal_pose_indices[local:local+1]), seeds)
    room.active[:] = False
    live = np.arange(n)
    room.reset(lanes=live, goal_indices=goals, start_indices=starts, seeds=seeds, render=False)
    traces = [dict(nodes=[int(i)], poses=[p.copy()], distances_m=[float(d)], actions=[],
                   rgb=[a.copy()], discrepancies=0) for i,p,d,a in zip(starts,room._poses_at(starts),
                                            room._center_distance(starts,goals),room._frames_at(starts))]
    for step in range(500):
        mu,sd = model.encode(cache.get(room.history_pose_indices[live]))
        actions = gate.act(mu,sd,torch.zeros(len(live),dtype=torch.long),room.allowed[live].numpy(),live)
        if replay:
            for k,i in enumerate(live):
                prescribed=jobs[i]['actions'][step]
                traces[i]['discrepancies'] += int(actions[k]!=prescribed)
                actions[k]=prescribed
        assert room.allowed[live,actions].all()
        _,done,timeout,_=room.step(actions,lanes=live)
        pid=room.pose_indices[live].numpy()
        poses=room._poses_at(pid)
        frames=room._frames_at(pid)
        distances=room._center_distance(pid,goals[live])
        for k,i in enumerate(live):
            t=traces[i]
            t['nodes'].append(int(pid[k]))
            t['poses'].append(poses[k].copy())
            t['rgb'].append(frames[k].copy())
            t['actions'].append(int(actions[k]))
            t['distances_m'].append(float(distances[k]))
            if done[k] or timeout[k]:
                t['poses']=np.asarray(t['poses'],dtype=float)
                t['summary']=summarize(room.scene,local,jobs[i],t['poses'],t['distances_m'],t['actions'],target_pose,maximum)
                assert (t['summary']['terminal']=='successful_STOP')==bool(room.last_success[i])
                if replay:
                    assert t['actions']==jobs[i]['actions']
                    np.testing.assert_allclose(t['poses'][:,[0,2,3]],jobs[i]['poses_xzyaw'],rtol=0,atol=.001)
                    np.testing.assert_allclose(t['distances_m'],jobs[i]['distances_m'],rtol=0,atol=.002)
                    t['summary']['replay_cpu_draw_mismatches']=t['discrepancies']
                else:
                    with (HERE / 'supplemental_attempts.jsonl').open('a',encoding='utf8') as out:
                        out.write(json.dumps(t['summary'],separators=(',',':'))+'\n')
        live=live[~(done|timeout).numpy()]
        if step%8==0: room.begin_wave()
        if not len(live): break
    return traces


def demo_jobs(room, gid, table, attempt, count):
    # Draw from the far end of the ordinary qualified position pool.
    mx=table.max()
    lower = max(3.5 if mx>=3.5 else 3 if mx>=3 else 0, mx-.65 if mx>=3.5 else mx-.12)
    if attempt>=4:
        lower=3.5 if mx>=3.5 else 3 if mx>=3 else mx-.28
    if attempt>=8:
        lower=3.0 if mx>=3 else mx-.35
    candidates=np.flatnonzero(table>=lower)
    assert len(candidates)>0
    r=np.random.default_rng(np.random.SeedSequence([2500,20270101,gid,attempt]))
    starts=r.choice(candidates,count,replace=len(candidates)<count)
    yaw=r.integers(24,size=count)
    return [dict(source='supplemental',trial=attempt*count+i,seed=int(r.integers(2**32)),start=int(24*s+h))
            for i,(s,h) in enumerate(zip(starts,yaw))]


def choose(room, model, cache, gid, group, waves):
    prefix='goal_%02d'%gid
    if (ROUTES/(prefix+'.json')).exists():return
    g=gid%5; node=int(room.goal_pose_indices[g])
    target=room._anchors[node].copy()
    target_rgb=room._images[node].copy()
    table=np.load(ASSET/(room.scene+'.distances.npy'))[:,g]
    mx=float(table.max())
    rows=load_registered(room.scene,node)
    threshold=3.5 if mx>=3.5 else 3. if mx>=3. else mx-.15
    print('registered',gid, len(rows),'max',rows[0]['start_distance_m'] if rows else None,
          'target distance',threshold,flush=True)
    accepted=[]
    if rows:
        row=dict(rows[0],source='registered')
        tr=walk(room,model,cache,[row],g,mx,True)[0]
        assert tr['summary']['terminal']=='successful_STOP'
        accepted=[tr]
        if tr['summary']['start_distance_m']>=threshold:
            save(tr,tr['rgb'],target,target_rgb,prefix)
            return
    for attempt in range(waves):
        jobs=demo_jobs(room,gid,table,attempt,group)
        tr=walk(room,model,cache,jobs,g,mx)
        ok=[t for t in tr if t['summary']['terminal']=='successful_STOP']
        print('demo',gid,'wave',attempt+1,'successes',len(ok),'of',len(jobs),flush=True)
        if ok:
            accepted.extend(ok)
            if max(t['summary']['start_distance_m'] for t in accepted)>=threshold: break
    if accepted:
        best=max(accepted,key=lambda t:(t['summary']['start_distance_m'],-t['summary']['steps']))
        save(best,best['rgb'],target,target_rgb,prefix)
    else:
        print('unresolved',gid,flush=True)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--goals',nargs='+',type=int,default=FREEZE['evaluation_reference_indices'],choices=FREEZE['evaluation_reference_indices'])
    ap.add_argument('--group',type=int,default=6)
    ap.add_argument('--waves',type=int,default=12)
    args=ap.parse_args()
    import psutil
    if os.name=='nt': psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    ROUTES.mkdir(exist_ok=True)
    wire_player()
    model=load_model(MODEL,device='cpu')
    vision=FrozenResNet50(Path(os.getenv('VUSFA_VISION_WEIGHTS',CFG['vision_weights'])),device='cpu')
    with closing(fine_native.NativeFineService(CAT['room_order'][0])):
        for scene in dict.fromkeys(CAT['room_order'][g//5] for g in args.goals):
            with closing(open_scene(scene,args.group)) as room:
                cache=FrozenFeatureCache(room,vision,batch_size=12,capacity=8192)
                for gid in args.goals:
                    if CAT['room_order'][gid//5]==scene:
                        choose(room,model,cache,gid,args.group,args.waves)


if __name__=='__main__':
    main()
