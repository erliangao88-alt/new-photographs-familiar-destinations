"""Register reference images, similarity groups and random trials before navigation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
KEY = 20261126963
NAMES = ['柜子', '窗户正面', '冰箱', '置物架', '凳子']


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, data):
    result = json.dumps(data, indent=2, ensure_ascii=False).encode('utf8')
    if path.exists() and path.read_bytes()!=result:
        raise ValueError(f'Conflicting registration: {path}')
    path.write_bytes(result)


def main(stage, assets, features, distances_file):
    stage.mkdir(exist_ok=True, parents=True)
    anchors = assets / 'anchors'
    known = np.array(json.loads((anchors/'FloorPlan1.json').read_bytes())['goal_pose_indices'])
    p = np.load(anchors/'FloorPlan1.poses.npy')
    nodes=np.arange(0,len(p),6)
    with np.load(assets/'cardinal/FloorPlan1.npz') as v:
        assert np.allclose(v['poses'],p[nodes],atol=1e-3,rtol=0) and len(nodes)==680
    assert np.isin(known,nodes).all() and len(known)==5
    feature_file=features
    feat=np.load(feature_file,mmap_mode='r')[nodes].astype('float64'); feat/=np.linalg.norm(feat,axis=1)[:,None]
    sim=np.clip(feat @ feat[known//6].T,-1,1); score=sim.max(axis=1)
    novel=np.flatnonzero(~np.isin(nodes,known)); ranked=novel[np.lexsort((nodes[novel],score[novel]))]
    low=set(nodes[ranked[:len(ranked)//2]].tolist()); high=set(nodes[ranked[len(ranked)//2:]].tolist())
    dist_file=distances_file; d=np.load(dist_file)
    assert d.shape==(170,170) and np.isfinite(d).all() and np.allclose(d,d.T,atol=1e-4) and np.allclose(np.diag(d),0)
    cell=np.arange(len(p))//24; yaw=p[:,3]; da=lambda x,y:abs((x-y+180)%360-180)
    train_masks=(d[cell[:,None],known[None,:]//24]<=1)&(da(yaw[:,None],yaw[known][None,:])<=25)
    goals=[]; plan=[]
    for j,gg in enumerate(nodes):
        g=int(gg); cls='low' if g in low else 'high' if g in high else 'known'; nd=int(sim[j].argmax())
        distances=d[cell,g//24]; ang=da(yaw,yaw[g]); legal=(distances<=1)&(ang<=25)
        locomotion_reset_ok=np.linalg.norm(p[:,[0,2]]-p[g,[0,2]],axis=1)>.125
        idx=np.flatnonzero(~legal & np.isfinite(distances) & locomotion_reset_ok); assert len(idx)>0 and not (idx==g).any()
        trdist=d[g//24,known//24]; trangle=da(yaw[g],yaw[known]); near=int(np.argmin(trdist))
        overlap=(train_masks&legal[:,None]).any(axis=0)
        possible=(trdist<=2.0001)&(trangle<=50.0001)
        name=NAMES[known.tolist().index(g)] if cls=='known' else f'厨房位姿 {g:04}'
        file=f'目标图/{cls}/view_{g:04d}.png'
        row=dict(goal=g,group=cls,name=name,cardinal_id=j,similarity=float(score[j]),cell=int(g//24),x=float(p[g,0]),z=float(p[g,2]),yaw=float(yaw[g]),nearest_training=int(known[nd]),nearest_training_name=NAMES[nd],all_cosines=sim[j].tolist(),nearest_geo_m=float(trdist[near]),nearest_geo_heading_deg=float(trangle[near]),nearest_geo_training=int(known[near]),distance_to_visual_nearest=float(trdist[nd]),heading_gap_to_visual_nearest=float(trangle[nd]),train_overlap_anchor=bool(overlap.any()),overlaps_training_goal_ids=known[overlap].tolist(),possible_train_overlap=bool(possible.any()),n_valid_starts=len(idx),image=file)
        goals.append(row)
        rg=np.random.default_rng(np.random.SeedSequence([KEY,g]))
        for t in range(1,11):
            n=int(rg.choice(idx)); seed=int(rg.integers(0,2**32-1)); plan.append(dict(goal=g,trial=t,start=n,seed=seed,group=cls,similarity=float(score[j]),start_distance_m=float(distances[n]),initial_heading_error_deg=float(ang[n])))
    assert len(plan)==6800 and len(low)==337 and len(high)==338
    save(stage/'goals.json',goals);save(stage/'plan.json',plan)
    reg=dict(seed=KEY,protocol='10 independent uniform reachable unsolved native start poses with replacement per target; dual sampled encodings, native 5 actions, local valid STOP; cap 500',goal_reference='all 680 quarter-turn reference poses in room original catalog; navigation uses all 24 native headings and continuous translation',split='Rank held-out goals once by maximum frozen ResNet-50 cosine vs the five training goal images. Lower 337 and upper 338. Ties sorted by native node ID.',low_max=float(score[ranked[336]]),high_min=float(score[ranked[337]]),feature_sha256=digest(feature_file),distance_sha256=digest(dist_file),plan_sha256=digest(stage/'plan.json'),goals_sha256=digest(stage/'goals.json'),reference_pose_sha256=digest(anchors/'FloorPlan1.poses.npy'),checkpoint_sha256='f16a353a87f3fb4b259e220c1515a5185c8ad8784dd776c1eb04315c0fc625f3',reference_goal_count=len(goals))
    save(stage/'preregistration.json',reg)

    print('Registered', len(goals), 'goals and', len(plan), 'trials')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--assets', type=Path, required=True, help='window1218_assets directory')
    ap.add_argument('--features', type=Path, required=True, help='anchor_resnet.npy')
    ap.add_argument('--distances', type=Path, required=True)
    args = ap.parse_args()
    main(args.out, args.assets, args.features, args.distances)
