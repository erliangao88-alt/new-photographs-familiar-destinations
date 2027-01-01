"""Census of familiar held-out reference images on measured four-heading graphs."""
import argparse
import gzip
import json
import time
import numpy as np
import torch
from register import cardinal_distance
from prepare import HERE,ROOT,read,positions,yaw
from grid_engine import load_model,rollout

def run(model,scene,rec,method,batch):
    jobs=read(HERE/(scene+'.cardinal.jobs.json'))
    jobs_native=read(HERE/(scene+'.native.jobs.json'))
    selected=set(j['goal'] for j in jobs_native if j['experiment']=='heldout')
    if method=='sf':jobs=[j for j in jobs if j['experiment']=='swap' or (j['experiment']=='heldout' and j['goal'] in selected)]
    p=positions(scene,rec)
    known=np.array(read(HERE/(scene+'.calibration.json'))['references'])
    nodes=np.r_[np.arange(0,len(p),6),known[known%6!=0]]
    inverse={int(g):i for i,g in enumerate(nodes)}
    feats=np.load(HERE/(scene+'.features.npy'),mmap_mode='r')[nodes]
    with np.load(rec['cardinal']) as v: cardinal=v['transitions']
    trans=np.zeros((len(nodes),4),np.int64)
    trans[:len(cardinal)]=cardinal[:,:4]
    trans[len(cardinal):]=np.arange(len(cardinal),len(nodes))[:,None]
    d=cardinal_distance(scene,rec)
    near=lambda a,b:d[nodes[a]//24,nodes[b]//24]
    dest=HERE/(scene+'.cardinal.'+method+'.jsonl.gz')
    if dest.exists():return
    partial=dest.with_suffix('.partial')
    with gzip.open(partial,'wt',encoding='utf8',compresslevel=1) as f:
        for off in range(0,len(jobs),batch):
            part=jobs[off:off+batch]
            local=[{**j,'goal':inverse[j['goal']],'start':inverse[j['start']]} for j in part]
            rows=rollout(model,feats,p[nodes],trans,local,near,method,known=[inverse[g] for g in known])
            for j,r in zip(part,rows):
                r['goal']=j['goal'];r['start']=j['start']
                path=nodes[r.pop('state_ids')];r['state_ids']=path.tolist()
                r['start_train_distances_m']=d[j['start']//24,known//24].tolist()
                r['final_train_zone_ids']=nodes[r['final_train_zone_ids']].tolist()
                if 'cross_goal' in r:
                    cg=r['cross_goal']
                    r['cross_stop']=bool(r['stop'] and d[path[-1]//24,cg//24]<=1 and yaw(p[path[-1],3],p[cg,3])<25)
                f.write(json.dumps(r,separators=(',',':'))+'\n')
            f.flush()
            print(time.strftime('%H:%M:%S'),scene,method,min(off+batch,len(jobs)),'/',len(jobs),flush=True)
    partial.replace(dest)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',type=int,default=700)
    args=ap.parse_args()
    torch.set_num_threads(2)
    m=load_model()
    for method in ('actor','sf'):
        for scene,rec in read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms'].items():run(m,scene,rec,method,args.batch)

