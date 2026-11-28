"""Score matched A/B counterfactual trajectories against both goals at each radius."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_GALLERY = HERE / "unpacked" / "actor_stage" / "goals.json"


def compute(stage, gallery):
    gallery_yaw = {r['goal']: r['yaw'] for r in json.loads(gallery.read_bytes())}
    plan = {(j['pair_id'], j['trial'], j['arm']):j for j in json.loads((stage/'extra_plan.json').read_bytes())}
    records = []
    for policy in ('actor','sf'):
        items = {}
        for line in (stage/f'extra_{policy}.jsonl').read_bytes().splitlines():
            r=json.loads(line)
            key=(r['pair_id'], r['trial'], r['arm'])
            assert key in plan and key not in items and all(plan[key][v]==r[v] for v in ('start','seed','goal','cross_goal'))
            items[key]=r
        assert set(items)==set(plan)
        for (pair,trial), _ in sorted({(p,t):True for p,t,_ in items}.items()):
            ab=[items[pair,trial,arm] for arm in ('A','B')]
            a,b=ab
            assert (a['start'],a['seed'],a['goal'],a['cross_goal'])==(b['start'],b['seed'],b['cross_goal'],b['goal'])
            for radius in (1.,.5,.25):
                both=[]
                for r in ab:
                    yaw=np.array(r['poses_xzyaw'])[:,2]
                    decisions=r['actions']; assert len(decisions)==r['steps']==len(yaw)-1
                    stop=decisions[-1]==4; assert stop==r['stop']
                    scores={}
                    for tag, goal, field in [('own',r['goal'],'distances_m'),('other',r['cross_goal'],'cross_distances_m')]:
                        dist=np.asarray(r[field]); assert len(dist)==len(yaw) and np.isfinite(dist).all()
                        eligible=(dist<=radius)&(np.abs((yaw-gallery_yaw[goal]+180)%360-180)<25)
                        assert not eligible[0]
                        scores[tag+'_hit']=int(eligible.any())
                        scores[tag+'_stop']=int(eligible[-1] and stop)
                    if radius==1:
                        assert scores['own_hit']==r['entered_stop_zone'] and scores['own_stop']==r['success']
                    assert scores['own_stop']+scores['other_stop']<=1
                    both.append(scores)
                z=dict(policy=policy, group=a['group'],pair=pair,trial=trial,radius=radius,
                       start=a['start'],seed=a['seed'],goal_a=a['goal'],goal_b=b['goal'],
                       identical_actions=int(a['actions']==b['actions']),initial_action_changed=int(a['actions'][0]!=b['actions'][0]))
                for kind in ('stop','hit'):
                    for i,arm in enumerate(('a','b')):
                        for tag in ('own','other'):
                            z[f'{arm}_{tag}_{kind}']=both[i][tag+'_'+kind]
                    z['correct_'+kind]=sum(t['own_'+kind] for t in both)/2
                    z['wrong_'+kind]=sum(t['other_'+kind] for t in both)/2
                    z['benefit_'+kind]=z['correct_'+kind]-z['wrong_'+kind]
                    z['both_correct_'+kind]=both[0]['own_'+kind]*both[1]['own_'+kind]
                records.append(z)
    out=stage/'statistics';out.mkdir(exist_ok=True)
    with (out/'cross_scoring.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader();w.writerows(records)
    results=[]
    metrics=['correct_stop','wrong_stop','benefit_stop','both_correct_stop','correct_hit','wrong_hit','benefit_hit','both_correct_hit','identical_actions','initial_action_changed']
    for radius in (1.,.5,.25):
        for group in ('low','high','all'):
            clusters=defaultdict(list)
            for r in records:
                if r['radius']==radius and group in ('all',r['group']):
                    clusters[(r['policy'],r['pair'])].append(r)
            pairs=sorted(p for k,p in clusters if k=='actor')
            rng=np.random.default_rng(20261128)
            draws=rng.integers(len(pairs),size=(5000,len(pairs)))
            arms={}
            for policy in ('actor','sf'):
                groups=[clusters[(policy,p)] for p in pairs]
                assert all(len(x)==10 for x in groups)
                arms[policy]=np.array([[np.mean([r[m] for r in g]) for m in metrics] for g in groups])
            for label,values in [*arms.items(),('sf_minus_actor',arms['sf']-arms['actor'])]:
                boot=values[draws].mean(axis=1); points=values.mean(0)
                results.append(dict(policy=label,radius=radius,group=group,n_pairs=len(pairs),trials_per_image=10,
                     metrics={m:{'rate':float(points[i]),'ci95':np.quantile(boot[:,i],[.025,.975]).tolist()} for i,m in enumerate(metrics)}))
    (out/'cross_summary.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',type=Path,default=HERE/'unpacked');ap.add_argument('--gallery',type=Path,default=DEFAULT_GALLERY)
    arg=ap.parse_args();compute(arg.stage,arg.gallery)
