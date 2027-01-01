"""Check appearance interventions for both V3 latent codes. Only Python 3 and NumPy are required."""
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
def rescore(mode,method,base):
    metadata=read(base/'data'/'rooms.json')
    arrays={}
    for s in SCENES:
        with np.load(base/'data'/(s+'.geometry.npz')) as f:arrays[s]={k:f[k] for k in f.files}
    assert sum(len(r['scoring_reference_pose_ids']) for r in metadata.values())==19
    requests={}
    for scene in SCENES:
        jobs=read(base/'reproduction'/'evaluation'/f'{scene}.{mode}.jobs.json')
        assert len(jobs)==50
        for j in jobs:
            requests[scene,j['trial']]=(j['goal'],j['seed'],j['start'])
    scores={}
    directory=base if method=='actor' else ROOT
    with gzip.open(directory/'data'/(mode+'.jsonl.gz'),'rt',encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line)
            scene=r['scene'];condition=r['condition'];trial=r['trial'];g=r['goal']
            asset=arrays[scene];goal=asset['poses'][g];refs=np.asarray(metadata[scene]['scoring_reference_pose_ids'])
            assert requests[scene,trial]==(g,r['seed'],r['start'])
            assert r['method']==method and r['protocol']==mode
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
            assert len(refs)==len(final_ref) and np.all(np.isfinite(final_ref))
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

ARMS=(('target','original'),('background','original'),('stale','original'),('target','stale'))
ENCODINGS=('actor','mean')
DEFAULT_BASE=ROOT.parents[1]/'v3.0.0'/'appearance'
def summarize(mode,base):
    """Derive all comparisons from common paired rows and bootstrap indices."""
    raw={m:rescore(mode,m,base) for m in ENCODINGS}
    assert raw['actor'].keys()==raw['mean'].keys()
    for k in raw['actor']:
        assert raw['actor'][k][-2:]==raw['mean'][k][-2:]
    totals=[]; effects=[]
    for rooms in [[s] for s in SCENES]+[list(SCENES)]:
        label=rooms[0] if len(rooms)==1 else 'all'
        n=50*len(rooms)
        rng=np.random.default_rng(11201959)
        indices=rng.integers(50,size=(10000,len(rooms),50))
        # Each row uses the same within-room draw of the 50 registered trials
        # for all conditions and both latent codes. Keep the room weights fixed.
        weights=np.array([np.bincount(row,minlength=50*len(rooms)) for row in
                          (indices+50*np.arange(len(rooms))[None,:,None]).reshape(10000,-1)],dtype=np.int16)
        def contrast(kind,cmp,d):
            matrix=d.reshape(n,4).astype(np.int16)
            ci=np.quantile((weights@matrix)/n,[.025,.975],axis=0)
            for k,metric in enumerate(METRICS):
                col=matrix[:,k]
                effects.append(dict(protocol=mode,scene=label,comparison=kind,condition=cmp,metric=metric,
                    n_pairs=n,positive_pairs=int((col>0).sum()),negative_pairs=int((col<0).sum()),
                    paired_delta_pp=round(100*col.mean(),3),ci_low_pp=round(100*ci[0,k],3),
                    ci_high_pp=round(100*ci[1,k],3)))
        data={}
        for m in ENCODINGS:
            for c in CONDITIONS:
                values=np.asarray([[raw[m][s,c,t][:6] for t in range(50)] for s in rooms])
                data[m,c]=values[:,:,:4]
                hit,ok,bad,time,steps,old=values.sum(axis=(0,1)).tolist()
                assert ok+bad+time==n
                totals.append(dict(protocol=mode,scene=label,encoding=m,condition=c,n=n,
                    reach=hit,correct_stop=ok,wrong_stop=bad,timeout=time,reach_without_correct_stop=hit-ok,
                    wrong_stop_at_other_known=old,mean_steps=steps/n))
            for a,b in ARMS:
                contrast(m,a+' minus '+b,data[m,a]-data[m,b])
        diff={c:data['mean',c]-data['actor',c] for c in CONDITIONS}
        for c in CONDITIONS:
            contrast('mean minus actor',c,diff[c])
        for a,b in ARMS:
            contrast('interaction',a+' minus '+b,diff[a]-diff[b])
    return totals,effects
def tables(base,out,check=True):
    out.mkdir(exist_ok=True,parents=True)
    totals=[];effects=[]
    for mode in ['cardinal','native']:
        first,second=summarize(mode,base);totals+=first;effects+=second
    for name,rows in [('outcomes.csv',totals),('paired_effects.csv',effects)]:
        path=out/name
        save(path,rows)
        if check:
            assert path.read_text().splitlines()==(ROOT/'tables'/name).read_text().splitlines(),name
    # Published V3.0 outcomes and bootstrap intervals must agree to reporting precision.
    with (base/'tables'/'outcomes.csv').open(encoding='utf8') as f:
        prior=list(csv.DictReader(f))
    sample=[row for row in totals if row['encoding']=='actor']
    assert len(sample)==len(prior)==40
    for current,previous in zip(sample,prior):
        assert all(str(current[k])==v for k,v in previous.items()), (current,previous)
    with (base/'tables'/'paired_effects.csv').open(encoding='utf8') as f:
        prior=list(csv.DictReader(f))
    sample=[row for row in effects if row['comparison']=='actor']
    assert len(sample)==len(prior)==160
    for current,previous in zip(sample,prior):
        for k,v in previous.items():
            value=current[{'comparison':'condition','gains':'positive_pairs','losses':'negative_pairs'}.get(k,k)]
            if isinstance(value,str):assert value==v
            else:assert float(v)==value
    return totals,effects
def main():
    if not __debug__:raise RuntimeError('Run without -O to enable all checks.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'recomputed')
    parser.add_argument('--baseline',type=Path,default=DEFAULT_BASE,help='Extracted v3.0.0/appearance directory')
    cfg=parser.parse_args()
    receipt=read(ROOT/'manifest.json')
    assert receipt['checkpoint_round']==2500 and receipt['history_frames']==1
    assert receipt['checkpoint_sha256']==read(cfg.baseline/'verification'/'runtime_fingerprints.json')['model_sha256']
    for folder,key in [(ROOT,'files'),(cfg.baseline,'baseline_files')]:
        for f,h in receipt[key].items():
            path=folder/f
            if f.endswith(('.py','.json','.csv','.ps1','.cs','.md')):
                actual=hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            else:
                actual=sha(path)
            assert actual==h,f
    totals,effects=tables(cfg.baseline,cfg.output)
    for row in totals:
        if row['scene']=='all':
            print(row['protocol'],row['encoding'],row['condition'],'arrival',row['reach'],'STOP',row['correct_stop'],'/',row['n'])
    print('Verified 3,200 episodes: 1,600 sampled and 1,600 mean. All paired comparisons reproduced.')
if __name__=='__main__':
    main()
