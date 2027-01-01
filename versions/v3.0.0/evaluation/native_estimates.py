"""Registered equal-quota native 15-degree samples and prevalence-standardized contrasts."""
import argparse
from collections import defaultdict,Counter
import gzip
import json
import numpy as np
from prepare import HERE,read,write
from analyze import SCENES,readrows,clustered_ci,mean,summarize

def source_set(scene,tier):
    base=[r for r in readrows(HERE/(scene+'.native.actor.jsonl')) if r['experiment']=='heldout']
    ext=[]
    if tier:
        for r in readrows(HERE/(scene+'.expanded.actor.jsonl')):
            if tier==-1 or r['expansion_target_order']<tier:ext.append(r)
            if tier>0 and len(ext)==10*tier:break
    rows=base+ext
    n=read(HERE/(scene+'.calibration.json'))['heldout'] if tier==-1 else 8+tier
    assert len({(r['goal'],r['trial']) for r in rows})==len(rows)==n*10,(scene,len(rows),tier)
    assert all(v==10 for v in Counter(r['goal'] for r in rows).values())
    return rows

def aggregate(tier):
    rows=[]
    pop={}
    for scene in SCENES:
        cal=read(HERE/(scene+'.calibration.json'))
        refs=cal['references']
        pop[scene]=Counter((r['group'],r['possible_overlap']) for r in read(HERE/(scene+'.gallery.json')) if r['group']!='known')
        for r in source_set(scene,tier):
            dist=np.array(r['start_train_distances_m'])
            best=refs.index(r['nearest_training'])
            match=min((i for i in range(len(refs)) if i!=best),key=lambda i:abs(dist[i]-dist[best]))
            r.update(wrong_stop=r['stop'] and not r['success'],old_stop=bool(r['stop'] and r['final_train_zone_ids']),
                nearest_old=bool(r['stop'] and refs[best] in r['final_train_zone_ids']),
                matched_old=bool(r['stop'] and refs[match] in r['final_train_zone_ids']),correct_also_old=bool(r['success'] and r['final_train_zone_ids']),
                availability_gap_m=abs(dist[match]-dist[best]),cross_stop=False)
            rows.append(r)
    sums={}
    passes={}
    for room in ['all',*SCENES]:
        for grp in ('all','high','low'):
            for ov in ['all','disjoint','possible']:
                rr=[r for r in rows if (room=='all' or r['scene']==room) and (grp=='all' or r['group']==grp)
                    and (ov=='all' or r['possible_overlap']==(ov=='possible'))]
                key=f'{room}/{grp}/{ov}'
                sums[key]=summarize(rr)
                pa={}
                for reach,label in [(True,'passed'),(False,'never')]:
                    sub=[r for r in rr if not r['success'] and r['reach_1m']==reach]
                    pa[label]=dict(n=len(sub),old_stop=sum(r['old_stop'] for r in sub),outside=sum(r['stop'] and not r['old_stop'] for r in sub),
                        timeout=sum(r['timeout'] for r in sub),nearest_old=sum(r['nearest_old'] for r in sub))
                passes[key]=pa
    rng=np.random.default_rng(19591204); intervals={}
    # Sample goals within each room x similarity x overlap stratum. The gallery class sizes
    # supply the pre-registered population weights despite unequal overlap prevalence.
    for metric in ('success_1m','reach_1m','success_0p5m','success_0p25m'):
        data={}
        for sc in SCENES:
            for group in ('low','high'):
                for ov in (False,True):
                    trial=defaultdict(list)
                    for r in rows:
                        if (r['scene'],r['group'],r['possible_overlap'])==(sc,group,ov):trial[r['goal']].append(r[metric])
                    v=np.array([np.mean(a) for a in trial.values()])
                    data[sc,group,ov]=np.r_[v.mean(),v[rng.integers(len(v),size=(4000,len(v)))].mean(axis=1)]
        for label,oks in [('all',[False,True]),('disjoint',[False]),('possible',[True])]:
            byroom=[]
            for sc in SCENES:
                estimates=[]
                for group in ('low','high'):
                    w=[pop[sc][group,o] for o in oks]
                    estimates.append(np.average(np.stack([data[sc,group,o] for o in oks]),axis=0,weights=w))
                byroom.append(estimates[1]-estimates[0])
            v=np.mean(byroom,axis=0)*100
            intervals[metric+'/'+label]={'estimate_pp':float(v[0]),'ci95_pp':np.quantile(v[1:],[.025,.975]).tolist()}
    d=[r for r in rows if not r['possible_overlap']]
    attr=clustered_ci(d,'nearest_old','matched_old',stratify=None)
    e=[r for r in d if r['availability_gap_m']<=.5]
    write(HERE/f'native.actor.tier{tier}.json',
        dict(goals=len(rows)//10,trials=len(rows),expanded_goals_per_room=tier,summaries=sums,pass_through=passes,
             room_equal_population_weighted_high_minus_low=intervals,disjoint_nearest_minus_matched=attr,
             disjoint_nearest_minus_matched_within_half_m=dict(n=len(e),**clustered_ci(e,'nearest_old','matched_old',stratify=None))))
    print(tier,sums['all/all/all'],intervals['success_1m/all'],intervals['success_1m/disjoint'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tier',nargs='+',type=int)
    a=p.parse_args()
    for t in a.tier:aggregate(t)


