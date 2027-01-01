"""Independently rescore trajectories; validate preregistered job keys and geometry.

Requires NumPy only. Run from the downloaded evaluation folder. Candidate
goal and start IDs refer to stable 24-heading native anchor IDs in each room.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

SCENES=('FloorPlan1','FloorPlan201','FloorPlan301','FloorPlan401')
def read(path):
    op=gzip.open if str(path).endswith('.gz') else open
    with op(path,'rt',encoding='utf-8-sig') as f:return json.load(f)

def find(base,name):
    for path in [base/name,base/(name+'.gz')]:
        if path.exists():return path
    raise FileNotFoundError(name)

def traces(path):
    op=gzip.open if str(path).endswith('.gz') else open
    with op(path,'rt',encoding='utf-8-sig') as f:
        for line in f:
            assert line.endswith('\n'),f'uncommitted row: {path}'
            yield json.loads(line)

def key(r):
    return (r['experiment'],r['goal'],r['trial'])
def yaw(a,b):return np.abs((a-b+180)%360-180)

def run(base,protocol,method,extension,sf_trials=10):
    totals=defaultdict(Counter); strata=defaultdict(lambda:defaultdict(list))
    counts=Counter(); margin=180
    for scene in SCENES:
        geometry=np.load(base/(scene+'.geometry.npz'))
        poses=geometry['poses']; dist=geometry['cardinal_cell_distances_m']; ref=geometry['references']
        old=np.asarray(ref);ids=set(ref.tolist())
        gallery=read(find(base,scene+'.gallery.json'))
        valid={g['goal']:g for g in gallery}
        plan=read(find(base,scene+'.'+protocol+'.jobs.json'))
        if method=='mean':
            assert protocol=='native'
            assert all(r['experiment'] in ('known','heldout','swap') for r in plan)
        if method=='sf':
            selected={r['goal'] for r in read(find(base,scene+'.native.jobs.json')) if r['experiment']=='heldout'}
            plan=[r for r in plan if (r['experiment']=='swap' or (r['experiment']=='heldout' and r['goal'] in selected)) and r['trial']<sf_trials]
        source=[find(base,scene+'.'+protocol+'.'+method+'.jsonl')]
        if method=='mean':source.append(find(base,scene+'.control.mean.jsonl'))
        if extension and method=='actor' and protocol=='native':
            ext=read(find(base,scene+'.expanded.jobs.json'))
            if extension>0:ext=[r for r in ext if r['expansion_target_order']<extension]
            plan+=ext;source.append(find(base,scene+'.expanded.actor.jsonl'))
        lookup={key(r):r for r in plan};seen=set()
        assert len(lookup)==len(plan)
        for fname in source:
            for r in traces(fname):
                if 'expansion_target_order' in r and extension>0 and r['expansion_target_order']>=extension:continue
                if method=='sf' and r['trial']>=sf_trials:continue
                k=key(r)
                assert k in lookup and k not in seen,(scene,k)
                seen.add(k);j=lookup[k];goal=r['goal'];stats=totals[r['experiment']]
                assert r['start']==j['start'] and r['seed']==j['seed'] and r['scene']==scene and r['method']==method
                assert goal in valid and (r['group']=='known')==(goal in ids)
                if r['experiment']=='swap':assert r['cross_goal']==j['cross_goal'] and r['pair']==j['pair']
                n=r['steps']; a=np.array(r['actions'])
                assert len(a)==n and 0<n<=500 and (a>=0).all() and (a<=4).all() and not (a[:-1]==4).any()
                assert r['stop']==(a[-1]==4) and r['timeout']==(a[-1]!=4) and (r['stop'] or n==500)
                if protocol=='cardinal':
                    path=np.array(r['state_ids'],int);xyh=poses[path][:,[0,2,3]];dd=dist[path//24,goal//24]
                    assert (path%6==0).all()
                    after=np.where(a==4,path[:-1],geometry['cardinal_transitions'][path[:-1]//6,np.minimum(a,3)]*6)
                    assert np.array_equal(after,path[1:])
                    refdist=dist[path[-1]//24,old//24]
                    np.testing.assert_allclose(refdist,r['final_train_distances_m'],atol=.00001)
                else:
                    xyh=np.array(r['poses_xzyaw']);dd=np.array(r['distances_m'])
                    # Direct native off-grid distances are recorded by the qualified route field.
                    refdist=np.array(r['final_train_distances_m'])
                    np.testing.assert_allclose(xyh[0],poses[r['start'],[0,2,3]],atol=.0001)
                    np.testing.assert_allclose(xyh[-1],np.array(r['final_pose'])[[0,2,3]],atol=.0001)
                assert len(dd)==len(xyh)==n+1
                angle=yaw(xyh[:,2],poses[goal,3]);margin=min(margin,float(np.min(abs(angle-25))))
                assert dd[0]>=.999999 and not(dd[0]<=1. and angle[0]<25)
                for radius,tag in [(1.,'1m'),(.5,'0p5m'),(.25,'0p25m')]:
                    hit=(dd<=radius)&(angle<25)
                    assert r['reach_'+tag]==bool(hit.any()) and r['success_'+tag]==bool(r['stop'] and hit[-1])
                    a1=np.flatnonzero(hit);assert r['first_hit_'+tag]==(int(a1[0]) if len(a1) else None)
                assert r['success']==r['success_1m'] and r['entered_stop_zone']==r['reach_1m']
                near=(refdist<=1)&(yaw(xyh[-1,2],poses[old,3])<25)
                assert sorted(old[near].tolist())==sorted(r['final_train_zone_ids'])
                assert not(r['success'] and near.any() and not r['possible_overlap'])
                stats['episodes']+=1;stats['reach']+=r['reach_1m'];stats['correct_stop']+=r['success'];stats['timeout']+=r['timeout']
                stats['wrong_stop']+=r['stop'] and not r['success'];stats['decisions']+=n
                stats['successful_also_old']+=bool(r['success'] and near.any())
                stats['pass_old']+=bool(r['reach_1m'] and not r['success'] and r['stop'] and near.any())
                stats['pass_outside']+=bool(r['reach_1m'] and not r['success'] and r['stop'] and not near.any())
                stats['pass_timeout']+=bool(r['reach_1m'] and r['timeout'])
                counts[scene]+=1
                if r['experiment']=='heldout':
                    for group in (['all','possible'] if r['possible_overlap'] else ['all','disjoint']):
                        strata[group][scene,r['group']].append(r['success'])
        assert seen==set(lookup),(scene,'missing',len(set(lookup)-seen))
    diff={}
    for sub,arr in strata.items():
        diff[sub]=100*float(np.mean([np.mean(arr[s,'high'])-np.mean(arr[s,'low']) for s in SCENES]))
    return dict(scene_counts=counts,scores=totals,strict_heading_margin_deg=margin,room_equal_observed_high_low_pp=diff)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--protocol',choices=['native','cardinal'],default='native')
    ap.add_argument('--method',choices=['actor','sf','mean'],default='actor')
    ap.add_argument('--expanded-goals-per-room',type=int,default=0,help='-1 uses all extra native held-out targets')
    ap.add_argument('--sf-trials',type=int,default=10)
    a=ap.parse_args()
    print(json.dumps(run(a.data,a.protocol,a.method,a.expanded_goals_per_room,a.sf_trials),indent=2))
