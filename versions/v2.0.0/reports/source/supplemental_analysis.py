"""Reproduce image--space association and stopping pose decomposition from per-trial evidence."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np

SCENES=('FloorPlan1','FloorPlan201','FloorPlan301','FloorPlan401')

def ranks(values):
    from itertools import groupby
    order=sorted(enumerate(values),key=lambda v:v[1])
    result=np.empty(len(order))
    k=0
    for _,items in groupby(order,lambda v:v[1]):
        ix=[j for j,_ in items]
        result[ix]=k+(len(ix)-1)/2
        k+=len(ix)
    return result

def open_text(path):
    final=path if path.exists() else path.with_name(path.name+'.gz')
    return gzip.open(final,'rt',encoding='utf8') if final.suffix=='.gz' else final.open(encoding='utf8')

def analyze(evaluation,complete):
    out={}; passed=defaultdict(int)
    for sc in SCENES:
        with open_text(evaluation/(sc+'.gallery.json')) as f:
            rr=[r for r in json.load(f) if r['group']!='known']
        rho=np.corrcoef(ranks([r['similarity'] for r in rr]),ranks([min(r['old_distance_m']) for r in rr]))[0,1]
        out[sc]=dict(targets=len(rr),rho=float(rho))
        for g in ('high','low'):
            items=[q for q in rr if q['group']==g]
            out[sc][g]=[sum(q['possible_overlap'] for q in items),len(items)]
        if not complete:continue
        seen=set()
        for name in ('.native.actor.jsonl','.expanded.actor.jsonl'):
            with open_text(evaluation/(sc+name)) as f:
                for line in f:
                    r=json.loads(line)
                    if r['experiment']!='heldout':continue
                    key=(r['goal'],r['trial'])
                    assert key not in seen
                    seen.add(key)
                    if r['reach_1m'] and not r['success']:
                        cat=('timeout' if r['timeout'] else
                             ('outside_radius' if r['final_distance_m']>1 else 'heading_only'))
                        old='old_stop' if r['stop'] and r['final_train_zone_ids'] else 'no_old_stop'
                        passed[cat+':'+old]+=1
        assert len(seen)==len(rr)*10,(sc,len(seen),len(rr)*10)
    return out,dict(passed)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('evaluation',type=Path);p.add_argument('output',type=Path);p.add_argument('--complete',action='store_true')
    a=p.parse_args();gal,events=analyze(a.evaluation,a.complete)
    a.output.mkdir(exist_ok=True,parents=True)
    (a.output/'gallery_by_room.json').write_text(json.dumps(gal,indent=2),encoding='utf8')
    if a.complete:(a.output/'pass_final_pose.json').write_text(json.dumps(events,indent=2),encoding='utf8')
