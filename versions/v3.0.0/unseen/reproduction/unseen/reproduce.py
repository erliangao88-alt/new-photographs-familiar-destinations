"""Recompute the published denominators and two endpoints from stored trajectories.

Run: python reproduce.py --output checks
Only NumPy is required. All bundle paths are relative to this script.
"""
import argparse
import hashlib
import csv
import gzip
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
ROOMS=["FloorPlan"+str(i) for i in (2,3,202,203,302,303,402,403)]
RADII=[(1.,"1m"),(.5,"0p5m"),(.25,"0p25m")]

def records(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        for line in stream: yield json.loads(line)

def write_csv(path,rows):
    rows=list(rows)
    with path.open("w",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)

def angle(a,b):
    return np.abs((a-b+180)%360-180)

def main(output):
    output.mkdir(parents=True,exist_ok=True)
    receipt=json.loads((ROOT/'provenance'/'features.json').read_text(encoding='utf8'))
    assert receipt['history_frames']==1 and receipt['checkpoint_round']==2500
    assert receipt['checkpoint_sha256']=='9d06bfc86bcf3944509261fdd72e48090e39fd318957e81ec7c30328098f5a7e'
    coverage=[]; per_goal=defaultdict(Counter)
    counts=defaultdict(Counter); inventories=[]; matched=[]; bucketed=defaultdict(list)
    baseline={(r['scene'],r['goal'],r['trial']):r for r in records(ROOT/'traces'/'familiar_matched.jsonl.gz')}
    for scene in ROOMS:
        with np.load(ROOT/'geometry'/(scene+'.npz')) as data:
            p,trans,dist=data['poses'],data['transitions'],data['cardinal_m']
        with np.load(ROOT/'features'/(scene+'.npz')) as data:
            f=data['features'].astype(np.float64); v=data['reference_features'].astype(np.float64)
            ref=data['references']; cutoff=float(data['cutoff'])
            cos=(f/np.linalg.norm(f,axis=1)[:,None]) @ (v/np.linalg.norm(v,axis=1)[:,None]).T
            similarity=cos.max(axis=1)
            original=receipt['rooms'][scene]['calibration']
            assert np.array_equal(ref,original['references']) and len(ref)==(4 if scene in ('FloorPlan202','FloorPlan203') else 5) and cutoff==original['threshold']
            assert len(p)==len(f) and len(trans)==len(p)
            assert np.isfinite(f).all() and np.isfinite(similarity).all()
        for group in ['high','low']:
            mask=(similarity>=cutoff)==(group=='high'); values=similarity[mask]
            inventories.append(dict(scene=scene,group=group,views=int(mask.sum()),cutoff=cutoff,
              minimum=values.min() if len(values) else '',median=np.median(values) if len(values) else '',
              maximum=values.max() if len(values) else ''))
        unique_episodes=set(); goals=defaultdict(set)
        for protocol in ['cardinal','native']:
            ptag='cardinal' if protocol=='cardinal' else 'fullnative'
            plans={(r.get('arm','cardinal'),r['goal'],r['trial']):r for r in records(ROOT/'plans'/(scene+'.'+ptag+'.jsonl.gz'))}
            for r in records(ROOT/'traces'/(scene+'.'+protocol+'.jsonl.gz')):
                arm=r.get('arm','cardinal'); g=r['goal']; group=r['group']
                assert g>=0 and g<len(f) and group==('high' if similarity[g]>=cutoff else 'low')
                assert np.isclose(similarity[g],r['similarity'],atol=1e-6) and r['nearest_training']==ref[cos[g].argmax()]
                unique_key=(arm,g,r['trial'])
                assert unique_key not in unique_episodes
                plan=plans.pop(unique_key)
                assert all(plan[k]==r[k] for k in plan)
                unique_episodes.add(unique_key);goals[arm,group].add(g)
                a=np.asarray(r['actions']); assert len(a)<=500 and (a[:-1]!=4).all()
                assert np.all((a>=0)&(a<=4)) and (len(a)==500 or a[-1]==4)
                if protocol=='cardinal':
                    path=np.asarray(r['state_ids'])
                    assert len(path)==len(a)+1 and path[0]==r['start']
                    assert np.array_equal(path[1:],np.where(a==4,path[:-1],trans[path[:-1],np.minimum(a,3)]))
                    d=dist[path//4,g//4]; heading=angle(p[path,3],p[g,3])
                else:
                    pos=np.asarray(r['poses_xzyaw'])
                    d=np.asarray(r['distances_m']); heading=angle(pos[:,2],p[g,3])
                    assert len(pos)==len(a)+1 and len(d)==len(pos)
                    assert np.allclose(pos[0], [p[r['start'],0],p[r['start'],2],r['heading']],atol=1e-5)
                    turns=(a==2)|(a==3); lengths=np.linalg.norm(np.diff(pos[:,:2],axis=0),axis=1)
                    assert np.all(lengths[turns | (a==4)] < .001)
                    assert np.allclose(angle(pos[1:,2],pos[:-1,2]),15*turns,atol=.05)
                    assert np.all((lengths<.001)|(abs(lengths-.25)<.001))
                    assert np.all(d >= np.linalg.norm(pos[:,:2]-p[g,[0,2]],axis=1)-.002)
                if protocol=='native':
                    assert d[0]>1.00001 and abs(d[0]-r['planned_distance_m'])<.001
                    assert np.isclose(lengths.sum(),r['path_m'],atol=.001)
                    assert np.allclose((np.diff(pos[:,2])+180)%360-180,(a==3)*15-(a==2)*15,atol=.05)
                assert d[0]>=.99999
                stopped=bool(a[-1]==4)
                assert stopped==r['stop'] and (not stopped)==r['timeout']
                for radius,key in RADII:
                    inside=(d<=radius)&(heading<25); arrive=bool(inside.any()); success=bool(stopped and inside[-1])
                    assert arrive==r['reach_'+key] and success==r['success_'+key]
                    assert not inside[0]
                    c=counts[arm,scene,group,radius]; c['episodes']+=1; c['reach']+=arrive
                    c['correct_stop']+=success; c['wrong_stop']+=stopped and not success; c['timeout']+=not stopped
                    c['reached_then_left']+=arrive and not inside[-1]
                    c['position_only_reach']+=d.min()<=radius
                    bygoal=per_goal[arm,scene,group,g,radius]
                    bygoal['cosine']=float(similarity[g]);bygoal['episodes']+=1
                    bygoal['reach']+=arrive;bygoal['correct_stop']+=success
                    bygoal['wrong_stop']+=stopped and not success;bygoal['timeout']+=not stopped
                if arm=='matched' and 'old_goal' in r:
                    old=baseline[r['reference_room'],r['old_goal'],r['old_trial']]
                    assert old['start']==r['old_start'] and old['seed']==r['seed'] and old['group']==group and not old['possible_overlap']
                    gaps=[abs(r['similarity']-old['similarity']),abs(r['start_distance_m']-old['start_distance_m']),
                          abs(r['detour']-r['old_detour']),r['bearing_difference_deg']]
                    matched.append(dict(scene=scene,group=group,goal=g,trial=r['trial'],reference_room=r['reference_room'],
                        old_goal=old['goal'],old_trial=old['trial'],cosine_gap=gaps[0],distance_gap_m=gaps[1],detour_gap=gaps[2],bearing_gap_deg=gaps[3],
                        old_reach=int(old['reach_1m']),new_reach=int(r['reach_1m']),old_stop=int(old['success_1m']),new_stop=int(r['success_1m'])))
            assert not plans
        for arm in ['cardinal','random','matched']:
            for group in ['high','low']:
                for radius,key in RADII:
                    counts[arm,scene,group,radius]['goals']=len(goals[arm,group])
    per_goal_rows=[]
    for (arm,scene,group,g,radius),c in sorted(per_goal.items()):
        assert c['episodes']==10
        per_goal_rows.append(dict(arm=arm,scene=scene,group=group,goal=g,radius_m=radius,
            **{k:c[k] for k in ['cosine','episodes','reach','correct_stop','wrong_stop','timeout']}))
    write_csv(output/'by_target.csv',per_goal_rows)
    all_counts=[]
    for (arm,scene,group,radius),c in sorted(counts.items()):
        row=dict(arm=arm,scene=scene,group=group,radius_m=radius,**{k:c[k] for k in
            ('goals','episodes','reach','correct_stop','wrong_stop','timeout','reached_then_left','position_only_reach')})
        assert row['episodes']==row['correct_stop']+row['wrong_stop']+row['timeout']
        assert row['correct_stop']<=row['reach']<=row['episodes']
        all_counts.append(row)
    write_csv(output/'room_counts.csv',all_counts)
    write_csv(output/'inventory.csv',inventories)
    write_csv(output/'matched_comparison.csv',matched)
    comparison=[]
    select=lambda r:(r['cosine_gap']<=.03 and r['distance_gap_m']<=.5 and
                     r['detour_gap']<=.25 and r['bearing_gap_deg']<=45.)
    for population,keep in [('all',lambda r:True),('caliper_sensitivity',select)]:
        for group in ('all','high','low'):
            sample=[r for r in matched if keep(r) and (group=='all' or r['group']==group)]
            comparison.append(dict(population=population,group=group,pairs=len(sample),
                unique_old_trials=len({(r['reference_room'],r['old_goal'],r['old_trial']) for r in sample}),
                distinct_new_targets=len({(r['scene'],r['goal']) for r in sample}),
                **{k:sum(r[k] for r in sample) for k in ['old_reach','new_reach','old_stop','new_stop']}))
    write_csv(output/'paired_totals.csv',comparison)
    totals=[]
    for arm in ('random','matched','cardinal'):
        for group in ('all','high','low'):
            rr=[r for r in all_counts if r['arm']==arm and r['radius_m']==1 and (group=='all' or r['group']==group)]
            totals.append(dict(arm=arm,group=group,**{k:sum(r[k] for r in rr) for k in
                              ('goals','episodes','reach','correct_stop','wrong_stop','timeout','reached_then_left','position_only_reach')}))
    write_csv(output/'pooled_totals.csv',totals)
    calibrated=[]
    for scene in ROOMS:
        row={'scene':scene}
        room_inventory=[r for r in inventories if r['scene']==scene]
        n=sum(r['views'] for r in room_inventory)
        row['gallery_views']=n
        for field in ('reach','correct_stop','wrong_stop','timeout'):
            estimate=0.
            for cell in room_inventory:
                c=counts['random',scene,cell['group'],1.]
                if cell['views']:estimate+=cell['views']/n*c[field]/c['episodes']
            row[field]=estimate
        calibrated.append(row)
    write_csv(output/'random_gallery_weighted_room_rates.csv',calibrated)
    n={arm:sum(row['episodes'] for row in all_counts if row['arm']==arm and row['radius_m']==1) for arm in ('cardinal','random','matched')}
    assert n['cardinal']==58640
    assert n['random']==10*sum(min(12,c['views']) for c in inventories)
    assert n['matched']==len(matched)
    assert len(matched)>0
    assert sum(r['views'] for r in inventories)==5864
    for arm in ['random','cardinal']:
        rng=np.random.default_rng(1101)
        common=[]
        for scene in ROOMS:
            both=[np.array([[row['reach']/row['episodes'],row['correct_stop']/row['episodes']]
                  for row in per_goal_rows if row['arm']==arm and row['scene']==scene and row['group']==group and row['radius_m']==1])
                  for group in ['high','low']]
            if all(len(arr)>0 for arr in both):common.append((scene,both))
        assert len(common)==4
        observed=[];resampled=[]
        for scene,(high,low) in common:
            observed.append(high.mean(axis=0)-low.mean(axis=0))
            def sample(v):
                # Compress all repeated endpoint pairs before drawing bootstrap frequency vectors.
                endpoints,counts=np.unique(v,axis=0,return_counts=True)
                return rng.multinomial(len(v),counts/len(v),size=10000)@endpoints/len(v)
            resampled.append(sample(high)-sample(low))
        delta=np.mean(observed,axis=0)
        intervals=np.quantile(np.mean(resampled,axis=0),[.025,.975],axis=0)
        for i,measure in enumerate(['reach','correct_stop']):
            coverage.append(dict(arm=arm,measure=measure,rooms=' '.join(scene for scene,_ in common),
                    high_minus_low_pp=100*delta[i],lower95_pp=100*intervals[0,i],upper95_pp=100*intervals[1,i]))
    write_csv(output/'common_support.csv',coverage)
    print(json.dumps(n))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--output',type=Path,default=ROOT/'checks')
    main(cli.parse_args().output)
