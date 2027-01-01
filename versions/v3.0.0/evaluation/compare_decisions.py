"""Supplementary mean-latent trials paired to the stratified and swapped Actor arms."""
from reproduce_familiar import read,find,traces,SCENES,key
from pathlib import Path
import argparse,json
from collections import Counter
import numpy as np

def calc(base):
    allrows=[]
    for sc in SCENES:
        act={key(r):r for r in traces(find(base,sc+'.native.actor.jsonl')) if r['experiment']!='known'}
        other={key(r):r for r in traces(find(base,sc+'.control.mean.jsonl'))}
        assert set(act)==set(other) and len(act)==160
        for k,a in act.items():
            b=other[k]
            assert (a['goal'],a['start'],a['seed'],a.get('cross_goal'))==(b['goal'],b['start'],b['seed'],b.get('cross_goal'))
            allrows.append((a,b))
    output={}
    for kind in ['heldout','swap']:
        d=[(a,b) for a,b in allrows if a['experiment']==kind]
        result={}
        for label,runs in zip(['actor','mean'],zip(*d)):
            result[label]=dict(n=len(runs),hit=sum(r['reach_1m'] for r in runs),stop=sum(r['success'] for r in runs),alternate=sum(r.get('cross_stop',False) for r in runs),also_old=sum(bool(r['success'] and r['final_train_zone_ids']) for r in runs),timeout=sum(r['timeout'] for r in runs),old_stop=sum(bool(r['stop'] and r['final_train_zone_ids']) for r in runs))
            if kind=='swap':
                pairs={}
                for trial in runs:pairs.setdefault((trial['scene'],trial['pair'],trial['trial']),[]).append(trial)
                assert len(pairs)==160 and all(len(group)==2 for group in pairs.values())
                result[label]['pairs_changed_endpoint']=int(sum(not np.allclose(u['final_pose'],v['final_pose'],atol=1e-4) for u,v in pairs.values()))
                result[label]['nearest_supplied']=sum(int(u['stop'] and u['nearest_training'] in u['final_train_zone_ids']) for pair in pairs.values() for u in pair)
                result[label]['nearest_other']=sum(int(u['stop'] and v['nearest_training'] in u['final_train_zone_ids']) for pair in pairs.values() for u,v in (pair,pair[::-1]))
                result[label]['pass_ended_at_reference']=sum(int(u['reach_1m'] and not u['success'] and u['stop'] and bool(u['final_train_zone_ids'])) for u in runs)
        result['actor_only']=sum(a['success'] and not b['success'] for a,b in d)
        result['mean_only']=sum(b['success'] and not a['success'] for a,b in d)
        output[kind]=result
    return output
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--output',type=Path)
    a=p.parse_args();s=json.dumps(calc(a.data),indent=2)
    if a.output:a.output.write_text(s+'\n',encoding='utf8')
    print(s)
