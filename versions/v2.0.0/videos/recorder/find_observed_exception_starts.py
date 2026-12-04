"""Find off-anchor start poses proved reachable by real actions in archived native rollouts."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import shapely

HERE=Path(__file__).resolve().parent
PROJECT=Path(os.environ["VUSFA_ROOT"])
sys.path.insert(0,str(PROJECT))
from vusfa.env.fine_distance_field import CollisionField


def main():
    cat=json.loads((PROJECT/'experiments/four_room/assets/catalog.json').read_bytes())
    explicit={}; samples={12:{},17:{}}; best={}
    run=PROJECT/'experiments/four_room/runs/FourRoom20_20261202_232459_860136/replay'
    files=sorted(run.glob('*.rollout.pt'), reverse=True)
    for gid,scene,local in ((12,'FloorPlan301',2),(17,'FloorPlan401',2)):
        rec=cat['rooms'][scene]; goal=np.asarray(rec['targets'][local]['pose']); src=Path(rec['anchors']); data=np.load(src/(scene+'.field.npz'))
        field=CollisionField(shapely.from_wkb(data['boundary'].tobytes()),data['vertices'],data['graph'],data['origin'],float(data['spacing']))
        explicit[gid]=(field,goal)
    for f in files:
        d=torch.load(f,mmap=True,map_location='cpu',weights_only=False)['transitions']
        poses=d['next_pose'].numpy(); rooms=d['room_index'].numpy(); path=d['path_increment'].numpy()
        for gid,room in ((12,2),(17,3)):
            # The surveyed extremal region is at this side of each room. Require a successful real translation.
            # For the sink every surveyed center with g > 3 - .05 - h/sqrt(2)
            # lies in x >= .30, z >= 3.525. Widen by >.068m to include the
            # entire modeled cell and the distance field's maximal .05m
            # projection allowance for a native position outside that cell.
            region=(poses[:,0]<-.72)&(poses[:,2]<-1.10) if gid==12 else (poses[:,0]>.23)&(poses[:,2]>3.45)
            take=np.flatnonzero((rooms==room)&(path>.20)&region)
            for row in take:
                p=poses[row]; key=tuple(np.round(p[[0,2]],5)); dest=samples[gid]
                if key not in dest:
                    dest[key]=dict(source=f.name,row=int(row),actual_pose=p.tolist(),preceding_pose=d['state_pose'][row].tolist(),action=int(d['actions'][row]))
    for gid,obs in samples.items():
        rows=list(obs.values())
        if rows:
            p=np.array([d['actual_pose'] for d in rows]);field,g=explicit[gid]
            ds=field.many(p,np.broadcast_to(g,p.shape));eu=np.linalg.norm(p[:,[0,2]]-g[[0,2]],axis=1)
            for row,heading,geodesic in zip(rows,eu,ds):
                row.update(euclidean_m=float(heading),geodesic_m=float(geodesic))
            rows.sort(key=lambda r:(r['euclidean_m']>3.0 and r['geodesic_m']>3.,r['geodesic_m']),reverse=True)
        best[gid]=dict(unique_positions_in_neighborhood=len(rows),poses=rows[:24])
    (HERE/'observed_exception_starts.json').write_text(json.dumps(dict(files_examined=len(files),by_goal=best),indent=2))
    print('files',len(files),{gid:(v['unique_positions_in_neighborhood'],v['poses'][:1]) for gid,v in best.items()})

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    main()

