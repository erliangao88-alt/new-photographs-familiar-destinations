"""Pack the native and cardinal rollout outputs into auditable trace files."""
from pathlib import Path
import argparse
import io
import json
import gzip
import sys
import numpy as np
from reanalyze import SCENES,DEFAULT_BASE,read,tables

def collect(tree,base,out):
    sys.path.insert(0,str(tree/'evaluation'))
    from prepare import ROOT,field_for
    sys.path.insert(0,str(ROOT))
    raw=tree/'appearance'
    (out/'data').mkdir(exist_ok=True,parents=True)
    catalog=read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms']
    metadata=read(base/'data/rooms.json')
    for mode in ['native','cardinal']:
        rows=[]
        for scene in SCENES:
            reg=metadata[scene]
            if mode=='native':
                paths=sorted((raw/'native_verified').glob(scene+'.native.*.jsonl'))
                assert len(paths)==6
                records=[json.loads(line) for f in paths for line in f.read_text().splitlines()]
                cfg=catalog[scene];field=field_for(scene,cfg)
                p=np.load(Path(cfg['anchors'])/(scene+'.poses.npy'))
                refs=p[reg['scoring_reference_pose_ids']]
                goal=p[reg['goal_anchor']]
                peak=0.
                for r in records:
                    final=np.asarray(r['final_pose'],dtype=np.float64)
                    d=field.many(np.broadcast_to(final,refs.shape),refs)
                    r['final_train_distances_m']=np.asarray(d).tolist()
                    poses=np.asarray(r['poses_xzyaw'])
                    path=np.column_stack((poses[:,0],np.full(len(poses),goal[1]),poses[:,1:]))
                    actual=field.many(path,np.broadcast_to(goal,path.shape))
                    peak=max(peak,float(np.max(np.abs(np.asarray(actual)-r['distances_m']))))
                print(scene,len(records),'native distance maximum error (m)',peak,flush=True)
                assert peak<.001
            else:
                with gzip.open(raw/f'{scene}.cardinal.episodes.jsonl.gz','rt',encoding='utf8') as stream:
                    records=[json.loads(line) for line in stream]
            assert len(records)==200 and all(r['method']=='mean' for r in records)
            rows.extend(records)
        with (out/'data'/(mode+'.jsonl.gz')).open('wb') as f:
            with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as gz:
                for r in sorted(rows,key=lambda x:(x['scene'],x['condition'],x['trial'])):
                    gz.write((json.dumps(r,separators=(',',':'),allow_nan=False)+'\n').encode('utf8'))
    # Rescore the fresh rollouts using the same geometry, reference set and paired trials.
    import reanalyze
    reanalyze.ROOT=out
    tables(base,out/'tables',check=False)
    print('Rebuilt 1,600 mean-code trajectories and both paired tables.')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree',type=Path,default=Path(__file__).parent/'rollout_tree')
    parser.add_argument('--baseline',type=Path,default=DEFAULT_BASE)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    collect(args.tree,args.baseline,args.output)

