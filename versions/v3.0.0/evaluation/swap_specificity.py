"""Paired, within-room image-pair bootstrap. No simulator or training packages."""
import numpy as np,json,argparse
from collections import defaultdict
from pathlib import Path
from reproduce_familiar import traces, SCENES, find

def compute(root):
    by={}
    for method,fn in [('actor','native.actor'),('mean','control.mean')]:
        rng=np.random.default_rng(25001204)
        means=[];draws=[];strata={}
        for sc in SCENES:
            pairs=defaultdict(list)
            for row in traces(find(root,f'{sc}.{fn}.jsonl')):
                if row['experiment']=='swap':pairs[row['pair'],row['trial']].append(row)
            diffs=defaultdict(list);sums=[0,0,0,0]
            assert len(pairs)==40
            for (pair,trial),(p,q) in sorted(pairs.items()):
                assert p['seed']==q['seed'] and p['start']==q['start']
                assert p['nearest_training']!=q['nearest_training'] and p['cross_goal']==q['goal'] and q['cross_goal']==p['goal']
                for a,b in [(p,q),(q,p)]:
                    assert not a['possible_overlap']
                    u=int(a['stop'] and a['nearest_training'] in a['final_train_zone_ids'])
                    v=int(a['stop'] and b['nearest_training'] in a['final_train_zone_ids'])
                    diffs[pair].append(u-v)
                    sums[0]+=u;sums[1]+=v;sums[2]+=int(a['stop'] and bool(a['final_train_zone_ids']));sums[3]+=a['success']
            assert len(diffs)==4 and all(len(z)==20 for z in diffs.values())
            vals=np.array([np.mean(g) for g in diffs.values()])
            means.append(vals.mean());draws.append(vals[rng.integers(4,size=(10000,4))].mean(1))
            strata[sc]=dict(supplied=sums[0],other=sums[1],any_reference=sums[2],correct=sums[3],pairs=np.round(vals*100,5).tolist())
        by[method]=dict(rooms=strata,mean_pp=100*float(np.mean(means)),ci95_pp=np.quantile(100*np.mean(draws,axis=0),[.025,.975]).tolist())
    return by
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--data',type=Path,default=Path(__file__).resolve().parent)
    a.add_argument('--output',type=Path)
    opt=a.parse_args();d=compute(opt.data)
    if opt.output:opt.output.write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
    print(json.dumps(d))
