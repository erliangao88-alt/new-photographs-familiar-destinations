"""Exploratory landmark hub counts. Uses paired disjoint goals in the native schedule."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
from analyze import HERE,ROOMS,read,rows,table

def measure(base,data,out):
    detail=[];agg=[];pairs={}
    for sc in ROOMS:
        refs=read(base/(sc+'.calibration.json'))['references']
        for mode,files in [('sampled',[base/(sc+'.native.actor.jsonl'),base/(sc+'.expanded.actor.jsonl')]),
                           ('mean',[base/(sc+'.control.mean.jsonl'),data/(sc+'.expanded.mean.jsonl.gz')])]:
            seen=set();counts=defaultdict(Counter); ambiguous=Counter()
            for f in files:
                for r in rows(f):
                    if r['experiment']!='heldout' or r['possible_overlap']:continue
                    k=(r['goal'],r['trial'],r['seed'],r['start'])
                    assert k not in seen and r['scene']==sc
                    seen.add(k)
                    c=counts[r['goal']]
                    c['n']+=1
                    if not r['stop']:continue
                    ids=r['final_train_zone_ids']
                    if len(ids)>1:ambiguous[r['goal']]+=1
                    if len(ids)==1:
                        assert not r['success'] and ids[0] in refs
                        c[ids[0]]+=1
            if mode=='sampled':pairs[sc]=seen
            else:assert pairs[sc]==seen
            for g,c in sorted(counts.items()):
                assert c['n']==10
                for h in refs:detail.append(dict(scene=sc,mode=mode,request=g,reference=h,unique_stops=c[h],starts=c['n'],ambiguous_stops_for_request=ambiguous[g]))
            for threshold in (6,7,8,9,10):
                for h in refs:
                    d=sum(v[h]>=threshold for v in counts.values())
                    agg.append(dict(scene=sc,mode=mode,threshold=threshold,reference=h,goals=len(counts),incoming_goals=d))
                assert sum(sum(v[h]>=threshold for v in counts.values()) for h in refs)<=len(counts)
    assert sum(map(len,pairs.values()))==14970
    table(out,'landmark_edges',detail)
    table(out,'landmark_degrees',agg)
    for m in ('sampled','mean'):
        for k in (6,7,8,9,10):
            group=[a for a in agg if a['threshold']==k and a['mode']==m]
            print(m,k,sum(a['incoming_goals'] for a in group),[a['incoming_goals'] for a in group])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',type=Path,default=HERE.parents[1]/'v3.0.0/evaluation')
    p.add_argument('--data',type=Path,default=HERE)
    p.add_argument('--out',type=Path,default=Path('landmark-checks'))
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    measure(a.baseline,a.data,a.out)
