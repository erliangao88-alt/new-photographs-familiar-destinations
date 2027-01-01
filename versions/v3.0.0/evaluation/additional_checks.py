"""Rebuild reference-panel, inference-mode and overlap tables (NumPy only).

Read from the familiar archive or this repository. Optional --v2 points to
the sibling versions/v2.0.0/evaluation for a common-identity comparison.
"""
from pathlib import Path
import csv,json,argparse
from collections import Counter,defaultdict
import numpy as np
from reproduce_familiar import SCENES,read,traces,find

def writecsv(path,rr):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
def panel(p,method):
    return {(sc,r['goal'],r['trial']):r for sc in SCENES for r in traces(find(p,sc+'.native.'+method+'.jsonl')) if r['experiment']=='known'}
def paired(ref,alt,keys):
    rr=[]
    for key in sorted(keys):
        a,b=ref[key],alt[key]
        assert a['start']==b['start'] and a['seed']==b['seed']
        rr.append(dict(scene=a['scene'],goal=a['goal'],trial=a['trial'],start=a['start'],seed=a['seed'],base_hit=int(a['reach_1m']),alt_hit=int(b['reach_1m']),base_stop=int(a['success']),alt_stop=int(b['success']),base_timeout=int(a['timeout']),alt_timeout=int(b['timeout']),base_first=a['actions'][0],alt_first=b['actions'][0]))
    d={k:sum(t[k] for t in rr) for k in ['base_hit','alt_hit','base_stop','alt_stop','base_timeout','alt_timeout']}
    d.update(n=len(rr),goals=len({(k[0],k[1]) for k in keys}),alt_only=sum(t['alt_stop']>t['base_stop'] for t in rr),base_only=sum(t['alt_stop']<t['base_stop'] for t in rr),first_action_changes=sum(t['base_first']!=t['alt_first'] for t in rr))
    # Conditional on this finite panel. Keep the 50 paired starts of each goal together.
    diffs=defaultdict(list)
    for t in rr:diffs[t['scene'],t['goal']].append(t['alt_stop']-t['base_stop'])
    g=np.array([np.mean(q) for q in diffs.values()]);rng=np.random.default_rng(250017)
    d.update(delta_pp=100*float(g.mean()),paired_goal_ci=np.quantile(100*g[rng.integers(len(g),size=(10000,len(g)))].mean(axis=1),[.025,.975]).tolist())
    return rr,d
def outcomes(rows):
    return dict(n=len(rows),arrivals=sum(r['reach_1m'] for r in rows),correct=sum(r['success'] for r in rows),timeouts=sum(r['timeout'] for r in rows),also_old=sum(bool(r['success'] and r['final_train_zone_ids']) for r in rows),passed_old=sum(bool(r['reach_1m'] and not r['success'] and r['stop'] and r['final_train_zone_ids']) for r in rows),passed_unattributed=sum(bool(r['reach_1m'] and not r['success'] and r['stop'] and not r['final_train_zone_ids']) for r in rows),passed_timeout=sum(bool(r['reach_1m'] and r['timeout']) for r in rows),half=sum(r['success_0p5m'] for r in rows),quarter=sum(r['success_0p25m'] for r in rows))
def calc(base,out,v2,controls):
    out.mkdir(parents=True,exist_ok=True)
    result={};control=[]
    a=panel(base,'actor');b=panel(base,'mean')
    assert len(a)==950 and set(a)==set(b)
    pairs,ab=paired(a,b,set(a))
    result['mean_minus_sampled']=ab
    print('Means versus samples',ab,flush=True)
    writecsv(out/'mean_pairs.csv',pairs)
    if v2:
        prev=panel(v2,'actor')
        common=set(prev)&set(a)
        _,result['v3_minus_v2_common']=paired(prev,a,common)
        print('Pairwise version contrast',result['v3_minus_v2_common'],flush=True)
    for sc in SCENES:
        for goal in read(base/(sc+'.calibration.json'))['references']:
            u=[a[k] for k in a if k[:2]==(sc,goal)]
            v=[b[k] for k in a if k[:2]==(sc,goal)]
            assert len(u)==len(v)==50
            control.append(dict(scene=sc,goal=goal,**outcomes(u),mean_arrivals=sum(r['reach_1m'] for r in v),mean_correct=sum(r['success'] for r in v),mean_timeouts=sum(r['timeout'] for r in v)))
    writecsv(out/'known_destinations.csv',control)
    result.update(known=outcomes(list(a.values())),means=outcomes(list(b.values())))
    if not controls:
        rows=[]
        for sc in SCENES:
            metadata={z['goal']:z for z in read(base/(sc+'.gallery.json')) if z['group']!='known'}
            for name in ['native.actor','expanded.actor']:
                for r in traces(find(base,sc+'.'+name+'.jsonl')):
                    if r['experiment']!='heldout':continue
                    assert all(r[k]==x for k,x in metadata[r['goal']].items())
                    for k in ['actions','poses_xzyaw','distances_m']:del r[k]
                    rows.append(r)
        assert len(rows)==26900
        result['novel']=outcomes(rows)
        newrefs=[]
        for sc in SCENES:
            gal=read(base/(sc+'.gallery.json'))
            for ref in read(base/(sc+'.calibration.json'))['references']:
                newrefs.append(dict(scene=sc,goal=ref,**{lab:sum(1 for z in rows if z['scene']==sc and z['stop'] and ref in z['final_train_zone_ids'] and pred(z)) for lab,pred in [('any',lambda r:True),('wrong',lambda r:not r['success']),('passed',lambda r:r['reach_1m'] and not r['success']),('correct',lambda r:r['success'])]}))
        result['old_assignments_nonexclusive']=newrefs
        trialcells=[]
        for sc in ['pooled']+list(SCENES):
            for group in ['all','high','low']:
                buf=[z for z in rows if sc in ('pooled',z['scene']) and group in ('all',z['group'])]
                for ov in ['all','possible','disjoint']:
                    t=[z for z in buf if ov=='all' or z['possible_overlap']==(ov=='possible')]
                    trialcells.append(dict(scene=sc,similarity=group,zone=ov,**outcomes(t)))
        writecsv(out/'trial_cells.csv',trialcells)
        contrast=[]
        for radius,metric in [(1.0,'success_1m'),(.5,'success_0p5m'),(.25,'success_0p25m')]:
            for ov in ['all','disjoint','possible']:
                vals=defaultdict(lambda:defaultdict(list))
                for r in rows:
                    geom=any(d<=2*radius+1e-4 and t<=50.0001 for d,t in zip(r['old_distance_m'],r['old_angle']))
                    if ov!='all' and geom!=(ov=='possible'):continue
                    vals[r['scene'],r['group']][r['goal']].append(int(r[metric]))
                rng=np.random.default_rng(19591204); groups={}
                for room in SCENES:
                    for s in ['low','high']:
                        v=np.asarray([np.mean(x) for _,x in sorted(vals[room,s].items())])
                        if not len(v):continue
                        groups[room,s]=(len(v),np.r_[v.mean(),v[rng.integers(len(v),size=(4000,len(v)))].mean(1)])
                common=[sc for sc in SCENES if (sc,'high') in groups and (sc,'low') in groups]
                if not common:continue
                for weight in ['room_equal','pooled']:
                    rec=dict(radius_m=radius,zone=ov,weight=weight,rooms=len(common));by={}
                    for s in ['low','high']:
                        ns,arr=zip(*(groups[sc,s] for sc in common))
                        by[s]=np.average(np.stack(arr),axis=0,weights=ns if weight=='pooled' else None)
                        rec[s+'_trials']=int(sum(ns)*10)
                        rec[s+'_successes']=int(round(sum(n*q[0]*10 for n,q in zip(ns,arr))))
                    v=(by['high']-by['low'])*100
                    rec.update(gap_pp=float(v[0]),ci_low=float(np.quantile(v[1:],.025)),ci_high=float(np.quantile(v[1:],.975)))
                    contrast.append(rec)
        writecsv(out/'overlap_sensitivity.csv',contrast)
        print('Novel destinations',result['novel'])
        for x in contrast[:4]:print(x)
    (out/('additional_checks.json' if not controls else 'known_checks.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out',type=Path,default=Path('rebuilt'))
    p.add_argument('--v2',type=Path)
    p.add_argument('--controls-only',action='store_true')
    opt=p.parse_args()
    calc(opt.data,opt.out,opt.v2,opt.controls_only)
