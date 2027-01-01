"""Optional native audit. Needs SciPy and Shapely plus the v3.0.0 training modules."""
from pathlib import Path
import argparse, sys, json
import numpy as np
import shapely
from analyze import ROOMS, rows, HERE
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v3',type=Path,default=HERE.parents[1]/'v3.0.0')
    ap.add_argument('--data',type=Path,default=HERE)
    ap.add_argument('--out',type=Path,default=Path('walking-check.json'))
    ap.add_argument('--baseline-only',action='store_true')
    args=ap.parse_args()
    sys.path.insert(0,str(args.v3.resolve()/'training'))
    from vusfa.env.fine_distance_field import CollisionField
    records={}
    for sc in ROOMS:
        with np.load(args.v3/'videos/geometry'/(sc+'.field.npz')) as f:
            field=CollisionField(shapely.from_wkb(f['boundary'].tobytes()),f['vertices'],f['graph'],f['origin'],float(f['spacing']))
        base=args.v3/'evaluation'
        with np.load(base/(sc+'.geometry.npz')) as f:poses=f['poses'];ref=f['references']
        files=[base/(sc+'.'+k+'.jsonl') for k in ['native.actor','expanded.actor','native.mean','control.mean']]
        if not args.baseline_only:files.append(args.data/(sc+'.expanded.mean.jsonl.gz'))
        for p in files:
            emax=0.;n=0;total=0
            for r in rows(p):
                # A route can repeatedly revisit a pose. Recompute each distinct (x,z)
                # to requested target, then recover the full time series.
                path=np.asarray(r['poses_xzyaw'],np.float32)
                xz,index=np.unique(path[:,:2],axis=0,return_inverse=True)
                q=np.zeros((len(xz),4),np.float32);q[:,[0,2]]=xz
                series=field.many(q,np.broadcast_to(poses[r['goal']],q.shape))[index.reshape(-1)]
                ends=field.many(np.broadcast_to(np.asarray(r['final_pose'],np.float32),(len(ref),4)),poses[ref])
                for a,b in [(series,np.array(r['distances_m'])),(ends,np.array(r['final_train_distances_m']))]:
                    assert a.shape==b.shape
                    emax=max(emax,float(abs(a-b).max()))
                    for z in (1.,.5,.25):assert np.array_equal(a<=z,b<=z),(sc,r['goal'],r['trial'],z)
                n+=1;total+=len(series)
            assert emax<.0001
            records[p.name]=dict(episodes=n,poses=total,max_error_m=emax)
            print(p.name,n,total,emax,flush=True)
    assert sum(t['episodes'] for t in records.values())==(29760 if args.baseline_only else 56340)
    args.out.write_text(json.dumps(records,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
