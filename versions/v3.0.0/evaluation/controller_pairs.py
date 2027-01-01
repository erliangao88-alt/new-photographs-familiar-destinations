"""Validate one-to-one Actor/SF counterfactuals and summarize the paired contrasts."""
from collections import defaultdict
import numpy as np
from analyze import SCENES,readrows,clustered_ci
from prepare import HERE,write
def uniq(rows):
    d={}
    for r in rows:
        key=r['experiment'],r['goal'],r['trial']
        assert key not in d;d[key]=r
    return d
def run(pr):
    result={}
    rows=[]
    for scene in SCENES:
        ext='.jsonl.gz' if pr=='cardinal' else '.jsonl'
        a=uniq(readrows(HERE/(scene+'.'+pr+'.actor'+ext)))
        s=uniq(readrows(HERE/(scene+'.'+pr+'.sf'+ext)))
        assert len(s)==160
        for k,sf in s.items():
            act=a[k]
            assert (sf['start'],sf['seed'],sf['goal'])==(act['start'],act['seed'],act['goal'])
            if sf['experiment']=='swap':assert sf['cross_goal']==act['cross_goal']
            row={key:sf[key] for key in ('experiment','scene','group','goal','trial','possible_overlap')}
            if 'pair' in sf:row['pair']=sf['pair']
            for field in ('reach_1m','success_1m','timeout','steps'):
                row['actor_'+field]=int(act[field]);row['sf_'+field]=int(sf[field])
            rows.append(row)
    for ex in ('swap','heldout'):
        rr=[r for r in rows if r['experiment']==ex]
        out={'pairs':len(rr),'n_targets':len({(r['scene'],r['goal']) for r in rr})}
        for metric in ('reach_1m','success_1m','timeout'):
            out[metric]=dict(actor=sum(r['actor_'+metric] for r in rr),sf=sum(r['sf_'+metric] for r in rr),
                actor_only=sum(r['actor_'+metric] and not r['sf_'+metric] for r in rr),
                sf_only=sum(r['sf_'+metric] and not r['actor_'+metric] for r in rr),
                sf_minus_actor=clustered_ci(rr,'sf_'+metric,'actor_'+metric,unit='pair' if ex=='swap' else 'goal',stratify=None))
        result[ex]=out
    return result
if __name__=='__main__':
    write(HERE/'paired_controller_contrasts.json',{pr:run(pr) for pr in ('native','cardinal')})
