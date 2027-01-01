"""Rescore both released trajectory datasets. Only Python 3 and NumPy are required."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SCENES=('FloorPlan1','FloorPlan201','FloorPlan301','FloorPlan401')
CONDITIONS=('original','target','background','stale')
METRICS=('reach','correct_stop','wrong_stop','timeout')
def read(path):
    return json.loads(path.read_bytes())
def angle(a,b):
    return np.abs((a-b+180)%360-180)
def save(path,rows):
    with path.open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def rescore(mode):
    metadata=read(ROOT/'data'/'rooms.json')
    arrays={}
    for s in SCENES:
        with np.load(ROOT/'data'/(s+'.geometry.npz')) as f:arrays[s]={k:f[k] for k in f.files}
    requests={}
    for scene in SCENES:
        jobs=read(ROOT/'reproduction'/'evaluation'/f'{scene}.{mode}.jobs.json')
        assert len(jobs)==50
        for j in jobs:
            requests[scene,j['trial']]=(j['goal'],j['seed'],j['start'])
    scores={}
    with gzip.open(ROOT/'data'/(mode+'.jsonl.gz'),'rt',encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line)
            scene=r['scene'];condition=r['condition'];trial=r['trial'];g=r['goal']
            asset=arrays[scene];goal=asset['poses'][g];refs=np.asarray(metadata[scene]['scoring_reference_pose_ids'])
            assert requests[scene,trial]==(g,r['seed'],r['start'])
            assert r['method']=='actor' and r['protocol']==mode
            assert g==metadata[scene]['goal_anchor'] and condition in CONDITIONS
            acts=np.array(r['actions'],dtype=int)
            assert 0<len(acts)<=500 and np.all((acts>=0)&(acts<=4)) and 4 not in acts[:-1]
            stop=acts[-1]==4
            if mode=='cardinal':
                path=np.array(r['state_ids'],dtype=int)
                assert path[0]==r['start'] and len(path)==len(acts)+1 and np.all(path%6==0)
                following=np.where(acts==4,path[:-1],6*asset['transitions'][path[:-1]//6,np.minimum(acts,3)])
                np.testing.assert_array_equal(path[1:],following)
                poses=asset['poses'][path]
                meters=asset['distance_quarter_steps'][path//24,g//24]*.25
                final_ref=asset['distance_quarter_steps'][path[-1]//24,refs//24]*.25
                heading=poses[:,3]
            else:
                poses=np.asarray(r['poses_xzyaw'])
                assert len(poses)==len(acts)+1 and np.allclose(poses[0],asset['poses'][r['start']][[0,2,3]],atol=.001)
                meters=np.array(r['distances_m'])
                assert np.isfinite(meters).all() and len(meters)==len(poses)
                heading=poses[:,2]; final_ref=np.asarray(r['final_train_distances_m'])
            assert meters[0]>=1. and (stop or len(acts)==500)
            assert len(acts)==r['steps'] and stop==r['stop'] and (not stop)==r['timeout']
            assert np.isclose(meters[-1],r['final_distance_m'])
            assert np.isclose(meters[0],r['start_distance_m'])
            assert not(meters[0]<=1. and angle(heading[0],goal[3])<25)
            if mode=='native':
                increments=np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1)
                dy=((np.diff(heading)+180)%360)-180
                assert np.all(increments[acts>=2]<.002)
                assert np.all(increments[acts<2]<.252)
                assert np.allclose(dy,np.select([acts==2,acts==3],[-15,15],default=0),atol=.04)
                assert np.allclose(poses[-1],np.asarray(r['final_pose'])[[0,2,3]],atol=.001)
            hit=np.abs(angle(heading,goal[3]))<25
            for radius,suffix in [(1.,'1m'),(.5,'0p5m'),(.25,'0p25m')]:
                inside=(meters<=radius)&hit
                assert r['first_hit_'+suffix]==(int(np.argmax(inside)) if inside.any() else None)
                assert inside.any()==r['reach_'+suffix] and (stop and inside[-1])==r['success_'+suffix]
            inside=(meters<=1)&hit
            wrong=bool(stop and not inside[-1])
            zone=refs[(final_ref<=1)&(angle(heading[-1],asset['poses'][refs,3])<25)].tolist()
            assert zone==r['final_train_zone_ids']
            k=(scene,condition,trial)
            assert k not in scores
            scores[k]=(int(inside.any()),int(stop and inside[-1]),int(wrong),int(not stop),len(acts),int(wrong and bool(zone)),r['seed'],r['start'])
    assert len(scores)==800
    for s in SCENES:
        for t in range(50):
            assert len({scores[s,c,t][-2:] for c in CONDITIONS})==1
    return scores
def summarize(mode,records):
    totals=[];intervals=[]
    for rooms in [[s] for s in SCENES]+[list(SCENES)]:
        label=rooms[0] if len(rooms)==1 else 'all'
        arrays={}
        for c in CONDITIONS:
            values=np.array([[records[s,c,t] for t in range(50)] for s in rooms])
            arrays[c]=values[:,:,:4]
            reach,correct,wrong,timeout,steps,old_zone=values[:,:,:6].sum(axis=(0,1)).tolist()
            n=50*len(rooms)
            totals.append(dict(protocol=mode,scene=label,condition=c,n=n,reach=reach,correct_stop=correct,
                wrong_stop=wrong,timeout=timeout,reach_without_correct_stop=reach-correct,
                wrong_stop_at_other_known=old_zone,mean_steps=steps/n))
        for a,b in [('target','original'),('background','original'),('stale','original'),('target','stale')]:
            d=arrays[a]-arrays[b]
            rng=np.random.default_rng(11201959)
            indices=rng.integers(50,size=(10000,len(rooms),50))
            samples=d[np.arange(len(rooms))[None,:,None],indices].mean(axis=(1,2))
            for k,name in enumerate(METRICS):
                ds=d[:,:,k];ci=np.quantile(samples[:,k],[.025,.975])
                intervals.append(dict(protocol=mode,scene=label,comparison=a+' minus '+b,metric=name,n_pairs=ds.size,
                    gains=int((ds>0).sum()),losses=int((ds<0).sum()),paired_delta_pp=round(100*ds.mean(),3),
                    ci_low_pp=round(100*ci[0],3),ci_high_pp=round(100*ci[1],3)))
    return totals,intervals
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'recomputed')
    out=parser.parse_args().output
    out.mkdir(exist_ok=True,parents=True)
    receipt=read(ROOT/'manifest.json')
    assert receipt['checkpoint_round']==2500 and receipt['history_frames']==1
    assert receipt['checkpoint_sha256']==read(ROOT/'verification'/'runtime_fingerprints.json')['model_sha256']
    for f,h in receipt['files'].items():
        assert sha(ROOT/f)==h,f
    totals=[];effects=[]
    for mode in ['cardinal','native']:
        first,second=summarize(mode,rescore(mode));totals+=first;effects+=second
    for name,table in [('outcomes.csv',totals),('paired_effects.csv',effects)]:
        path=out/name
        save(path,table)
        assert path.read_text().splitlines()==(ROOT/'tables'/name).read_text().splitlines(),name
    print('Verified 1,600 trajectories, all seed/start pairs, three thresholds and both published tables.')
if __name__=='__main__':
    main()
