"""Extra demo episodes with standard starts on approximately direct routes.

The position and initial yaw are selected here. Once the episode starts every
decision is the model's own stochastic draw. The actual audit never calls this.
"""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import record as r
import numpy as np
import torch


def jobs_for(room,gid,table,wave,lanes,low,offset):
    node=int(room.goal_pose_indices[gid%5])
    target=room._anchors[node]
    offsets=target[[0,2]]-room._anchors[::24][:,[0,2]]
    straight=np.linalg.norm(offsets,axis=1)
    valid=(table>=low)&(table<=low+.7)&(table-straight<=.035)
    if not valid.any():
        gap=np.where(table>=low,table-straight,np.inf)
        valid=(gap<=gap.min()+.12)&np.isfinite(gap)
    eligible=np.flatnonzero(valid)
    assert len(eligible)
    rng=np.random.default_rng(np.random.SeedSequence([20270101,2500,gid,wave,offset]))
    starts=rng.choice(eligible,size=lanes,replace=len(eligible)<lanes)
    bearings=np.rad2deg(np.arctan2(offsets[starts,0],offsets[starts,1]))
    face=np.rint(bearings/15.).astype(int)
    # Prefer direct, slightly oblique or reverse approaches; leave the policy unchanged.
    shifts=rng.choice([0,0,0,-1,1,-2,2,12,12,-11,11],size=lanes)
    direction=(face+shifts)%24
    if wave%3==1:
        direction[:lanes//3]=(int(round(target[3]/15.))+rng.integers(-1,2,size=lanes//3))%24
    if wave%3==2:
        direction[:lanes//3]=(3*np.rint(face[:lanes//3]/3.).astype(int))%24
    return [dict(source='supplemental',trial=offset+wave*lanes+k,start=int(j*24+a),seed=int(rng.integers(2**32)))
            for k,(j,a) in enumerate(zip(starts,direction))]


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--goals',nargs='+',type=int,choices=r.FREEZE['evaluation_reference_indices'],required=True)
    ap.add_argument('--waves',type=int,default=12)
    ap.add_argument('--lanes',type=int,default=8)
    ap.add_argument('--offset',type=int,default=10000)
    ap.add_argument('--minimum',type=float,default=3.5)
    args=ap.parse_args()
    if os.name=='nt':
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    r.ROUTES.mkdir(exist_ok=True)
    r.wire_player()
    model=r.load_model(r.MODEL, device='cpu')
    vision=r.FrozenResNet50(Path(os.getenv('VUSFA_VISION_WEIGHTS',r.CFG['vision_weights'])),device='cpu')
    with closing(r.fine_native.NativeFineService(r.CAT['room_order'][0])):
        for scene in dict.fromkeys(r.CAT['room_order'][gid//5] for gid in args.goals):
            with closing(r.open_scene(scene,args.lanes)) as room:
                cache=r.FrozenFeatureCache(room,vision,batch_size=12,capacity=8192)
                for gid in args.goals:
                    if r.CAT['room_order'][gid//5]!=scene:continue
                    g=gid%5
                    node=int(room.goal_pose_indices[g])
                    prefix='goal_%02d'%gid
                    meta=r.ROUTES/(prefix+'.json')
                    best=json.loads(meta.read_bytes())['start_distance_m'] if meta.exists() else 0.
                    table=np.load(r.ASSET/(scene+'.distances.npy'))[:,g]
                    maximum=float(table.max())
                    low=min(args.minimum,3. if maximum<args.minimum and maximum>=3. else maximum)
                    if best>=low:continue
                    for wave in range(args.waves):
                        jobs=jobs_for(room,gid,table,wave,args.lanes,low,args.offset)
                        traces=r.walk(room,model,cache,jobs,g,maximum)
                        ok=[t for t in traces if t['summary']['terminal']=='successful_STOP' and t['summary']['start_distance_m']>best]
                        print('supplemental',gid,wave,'successes',len(ok),'of',args.lanes,flush=True)
                        if ok:
                            winner=max(ok,key=lambda t:(t['summary']['start_distance_m'],-t['summary']['steps']))
                            r.save(winner,winner['rgb'],room._anchors[node],room._images[node],prefix)
                            break
                        del traces


if __name__=='__main__':
    main()
