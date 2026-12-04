"""Register all familiar cardinal goal images and their matched starting poses."""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('VUSFA_ROOT','C:/Users/Public/Robotics/VUSFA')).resolve()
sys.path.insert(0, str(ROOT))
from vusfa.vision import FrozenResNet50
from vusfa.env.fine_distance_field import CollisionField
import shapely

def read(path):
    return json.loads(Path(path).read_bytes())

def write(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".pending")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)

def yaw(a,b):
    return np.abs((a-b+180)%360-180)

def field_for(scene, room):
    with np.load(Path(room['anchors']) / (scene+'.field.npz')) as v:
        return CollisionField(shapely.from_wkb(v['boundary'].tobytes()),v['vertices'],v['graph'],v['origin'],float(v['spacing']))

def positions(scene,room):
    return np.load(Path(room['anchors']) / (scene + '.poses.npy'))

def distance_table(scene, room, p):
    f=HERE/(scene+'.distances.npy')
    if not f.exists():
        field=field_for(scene,room)
        cells=p[::24]
        d=np.empty((len(cells),len(cells)),np.float32)
        for i,g in enumerate(cells):
            d[:,i]=field.many(cells,np.broadcast_to(g,cells.shape))
        assert np.isfinite(d).all() and np.allclose(d,d.T,atol=.00015)
        np.save(f,d)
    return np.load(f)

def prepare(scene, room, cfg, vision, allowed):
    p=positions(scene,room)
    nodes=np.arange(0,len(p),6)
    known=np.array([room['goal_pose_indices'][i] for i in allowed])
    rgb=np.load(Path(room['anchors']) / (scene+'.rgb.npy'),mmap_mode='r')
    f=HERE/(scene+'.features.npy')
    if not f.exists():
        temp=f.with_suffix('.pending.npy')
        if scene=='FloorPlan1' and (HERE.parents[1]/'novel_forensic_1126'/'anchor_resnet.npy').exists():
            old=np.load(HERE.parents[1]/'novel_forensic_1126'/'anchor_resnet.npy')
            assert old.shape==(len(p),2048)
            np.save(temp,old)
        else:
            vec=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=(len(p),2048))
            for i in range(0,len(p),32):
                vec[i:i+32]=vision(rgb[i:i+32]).cpu().numpy()
            del vec
        temp.replace(f)
    feat=np.load(f,mmap_mode='r')
    vectors=feat[known].astype(float)
    np.save(HERE/(scene+'.reference_features.npy'),feat[known])
    a=feat[nodes].astype(float)
    sim=(a/np.linalg.norm(a,axis=1)[:,None]) @ (vectors/np.linalg.norm(vectors,axis=1)[:,None]).T
    candidates=np.flatnonzero(~np.isin(nodes,room['goal_pose_indices']))
    score=sim.max(axis=1); ranked=candidates[np.lexsort((nodes[candidates],score[candidates]))]
    threshold=float((score[ranked[len(ranked)//2-1]]+score[ranked[len(ranked)//2]])/2)
    write(HERE/(scene+'.calibration.json'),dict(scene=scene,threshold=threshold,references=known.tolist(),heldout=len(ranked),low=int((score[candidates]<threshold).sum()),high=int((score[candidates]>=threshold).sum())))
    print(scene,'threshold',threshold,flush=True)
    d=distance_table(scene,room,p)
    gallery=[]
    for g in np.r_[known,nodes[candidates]]:
        g=int(g); is_known=g in known
        cosine=1. if is_known else float(score[g//6])
        most=g if is_known else int(known[np.argmax(sim[g//6])])
        dist=d[g//24,known//24]
        angle=yaw(p[g,3],p[known,3])
        possible=bool(np.any((dist<=2.0001)&(angle<=50.0001)))
        gallery.append(dict(goal=g,group='known' if is_known else ('high' if cosine>=threshold else 'low'),similarity=cosine,nearest_training=most,possible_overlap=possible,old_distance_m=dist.tolist(),old_angle=angle.tolist()))
    write(HERE/(scene+'.gallery.json'),gallery)
    print(scene,'ready',len(gallery),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    cfg=read(ROOT/'experiments/four_room/config.json')
    catalog=read(ROOT/'experiments/four_room/assets/catalog.json')['rooms']
    freeze=HERE.parent/'freeze.json'
    if freeze.exists():
        ids=read(freeze)['evaluation_reference_indices']
    else:
        ids=[5*j+i for j,(scene,room) in enumerate(catalog.items()) for i,goal in enumerate(room['goal_pose_indices'])
             if goal in read(HERE/(scene+'.calibration.json'))['references']]
    vision=FrozenResNet50(cfg['vision_weights'],device='cuda')
    for j,(scene,room) in enumerate(catalog.items()):
        prepare(scene,room,cfg,vision,[i for i in range(5) if 5*j+i in ids])

