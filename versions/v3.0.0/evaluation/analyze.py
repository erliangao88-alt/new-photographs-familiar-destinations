"""Aggregate terminal classes, pass-through endpoints and goal-cluster intervals."""
import argparse
import collections
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from prepare import HERE, read, write
SCENES=('FloorPlan1','FloorPlan201','FloorPlan301','FloorPlan401')

def readrows(f):
    op=gzip.open if str(f).endswith('.gz') else open
    with op(f,'rt',encoding='utf8') as source:
        for line in source:
            if line.strip():yield json.loads(line)

def mean(x):
    return float(np.mean(x)) if len(x) else None

def summarize(rows):
    return {'n':len(rows),'goals':len({(r['scene'],r['goal']) for r in rows}),
            **{k:int(sum(r[k] for r in rows)) for k in ('reach_1m','success_1m','reach_0p5m','success_0p5m','reach_0p25m','success_0p25m','wrong_stop','timeout','old_stop','nearest_old','correct_also_old','matched_old','cross_stop')},
            'steps_mean':mean([r['steps'] for r in rows]),'max_steps':max([r['steps'] for r in rows],default=0)}

def clustered_ci(rows,value,subtract=None,unit='goal',stratify='group'):
    """Resample goals/pairs in rooms; preserve paired arms and within-goal trials."""
    if not rows:return {}
    rng=np.random.default_rng(19591204)
    estimates=[]
    for room in SCENES:
        g=[r for r in rows if r['scene']==room]
        if not g:continue
        def build(half):
            target=collections.defaultdict(list)
            for r in half:target[r[unit]].append(r[value]-(r[subtract] if subtract else 0))
            if not target:return None
            vals=np.asarray([np.mean(v) for v in target.values()])
            return np.r_[vals.mean(), vals[rng.integers(len(vals),size=(4000,len(vals)))].mean(axis=1)]
        if stratify:
            high=build([r for r in g if r[stratify]=='high']); low=build([r for r in g if r[stratify]=='low'])
            if high is None or low is None:continue
            estimates.append(high-low)
        else:estimates.append(build(g))
    if not estimates:return {}
    v=np.stack(estimates).mean(0)
    return {'estimate_pp':100*float(v[0]),'ci95_pp':(100*np.quantile(v[1:],[.025,.975])).tolist(),'rooms':len(estimates)}

def run(protocol,method):
    rows=[]
    for room in SCENES:
        ext='.jsonl.gz' if protocol=='cardinal' else '.jsonl'
        prefix='native' if protocol=='native_census' else protocol
        path=HERE/(room+'.'+prefix+'.'+method+ext)
        if not path.exists():continue
        refs=read(HERE/(room+'.calibration.json'))['references']
        import itertools
        data=readrows(path)
        if protocol=='native_census':
            data=itertools.chain(data,readrows(HERE/(room+'.expanded.actor.jsonl')))
        for r in data:
            last=r['final_train_zone_ids']
            ids=np.array(refs); j=refs.index(r['nearest_training'])
            short=np.array(r['start_train_distances_m'])
            valid=np.flatnonzero(ids!=ids[j])
            closest=valid[np.argmin(abs(short[valid]-short[j]))]
            r.update(wrong_stop=bool(r['stop'] and not r['success']),old_stop=bool(r['stop'] and last),
                nearest_old=bool(r['stop'] and r['nearest_training'] in last),
                matched_old=bool(r['stop'] and refs[closest] in last),matched_ref=refs[closest],
                accessibility_gap_m=float(abs(short[closest]-short[j])),correct_also_old=bool(r['success'] and last))
            r.setdefault('cross_stop',False)
            for field in ('actions','state_ids','distances_m','poses_xzyaw'):r.pop(field,None)
            rows.append(r)
    summaries=[];passed=[]; cis={}
    def add(group,data):
        summaries.append({'slice':group,**summarize(data)})
    known=[r for r in rows if r['experiment']=='known']
    for room in SCENES:
        for gid in sorted({r['goal'] for r in known if r['scene']==room}):
            add(room+'/known/'+str(gid),[r for r in known if r['scene']==room and r['goal']==gid])
    for exp in ('known','heldout','swap'):
        base=[r for r in rows if r['experiment']==exp]
        if not base:continue
        for room in ['all',*SCENES]:
            rr=[r for r in base if room=='all' or r['scene']==room]
            add(f'{room}/{exp}',rr)
            if exp=='known':continue
            for sub in ['all','disjoint','possible']:
                subrows=[r for r in rr if sub=='all' or (r['possible_overlap']==(sub=='possible'))]
                for grp in ('all','low','high'):
                    small=[r for r in subrows if grp=='all' or r['group']==grp]
                    if (sub,grp)!=('all','all'):add(f'{room}/{exp}/{sub}/{grp}',small)
                    for flag in ('passed','never'):
                        ss=[r for r in small if not r['success'] and r['reach_1m']==(flag=='passed')]
                        passed.append(dict(slice=f'{room}/{exp}/{sub}/{grp}/{flag}',n=len(ss),
                            old_stop=sum(r['old_stop'] for r in ss),outside=sum(r['stop'] and not r['old_stop'] for r in ss),
                            timeout=sum(r['timeout'] for r in ss),nearest_old=sum(r['nearest_old'] for r in ss)))
        if exp=='known':continue
        for sub in ('all','disjoint','possible'):
            rr=[r for r in base if sub=='all' or r['possible_overlap']==(sub=='possible')]
            for metric in ('success_1m','reach_1m','success_0p5m','success_0p25m'):
                cis[exp+'/'+sub+'/high_minus_low/'+metric]=clustered_ci(rr,metric,unit='pair' if exp=='swap' else 'goal')
            cis[exp+'/'+sub+'/nearest_minus_distance_matched']=clustered_ci(rr,'nearest_old','matched_old',unit='pair' if exp=='swap' else 'goal',stratify=None)
            rr_tight=[r for r in rr if r['accessibility_gap_m']<=.5]
            cis[exp+'/'+sub+'/nearest_minus_matched_gap_le_0p5m']={'n':len(rr_tight),**clustered_ci(rr_tight,'nearest_old','matched_old',unit='pair' if exp=='swap' else 'goal',stratify=None)}
        if exp=='swap':
            cis['swap/correct_minus_cross_stop']=clustered_ci(base,'success_1m','cross_stop',unit='pair',stratify=None)
    swap_endpoints={}
    bypair=collections.defaultdict(list)
    for r in rows:
        if r['experiment']!='swap':continue
        category=('instructed' if r['success'] else 'alternate' if r['cross_stop'] else 'timeout' if r['timeout'] else 'other_old' if r['old_stop'] else 'elsewhere')
        swap_endpoints[category]=swap_endpoints.get(category,0)+1
        bypair[(r['scene'],r['pair'],r['trial'])].append(r)
    pairs=list(bypair.values())
    complete=[x for x in pairs if len(x)==2]
    assert all(a['start']==b['start'] and a['seed']==b['seed'] and a['goal']==b['cross_goal'] for a,b in complete)
    paired={'n_pairs':len(complete),'both_correct':sum(a['success'] and b['success'] for a,b in complete),
        'identical_terminal_poses':sum(np.allclose(a['final_pose'],b['final_pose'],atol=.0001) for a,b in complete),
        'endpoints':swap_endpoints}
    out=HERE/(protocol+'.'+method+'.summary.json')
    write(out,dict(protocol=protocol,method=method,summaries=summaries,pass_through=passed,room_equal_goal_cluster_bootstrap=cis,paired=paired))
    print(protocol,method,[(r['slice'],r['n'],r['success_1m'],r['reach_1m']) for r in summaries if r['slice'] in ('all/heldout','all/known','all/swap')],cis.get('heldout/all/high_minus_low/success_1m'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('protocol',nargs='*',default=['cardinal','native'])
    args=p.parse_args()
    for protocol in args.protocol:
        for method in (('actor',) if protocol=='native_census' else ('actor','sf')):run(protocol,method)

