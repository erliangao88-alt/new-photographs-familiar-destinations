"""Recheck all native trials, then compare the two VUSFA encoding modes.

The v3.0.0 protocol, plans and trajectories are immutable inputs. Only the
26,580 additional mean-code trajectories are new in this folder. No Unity,
PyTorch, training data or GPU is needed to rescore. Requires Python and NumPy.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv, json, gzip, argparse, hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOMS=['FloorPlan1','FloorPlan201','FloorPlan301','FloorPlan401']
MODES=['sampled','mean']
RADII=[(1.,'1m'),(.5,'0p5m'),(.25,'0p25m')]
BUDGETS=[1,5,10,20,50,100,250,500]

def read(p):return json.loads(p.read_bytes())
def rows(p):
    if not p.exists():p=Path(str(p)+'.gz')
    with (gzip.open if p.suffix=='.gz' else open)(p,'rb') as f:
        for b in f:
            assert b.endswith(b'\n')
            yield json.loads(b)
def table(out,name,rr):
    with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rr[0]),lineterminator='\n')
        w.writeheader();w.writerows(rr)
def dump(out,name,d):
    (out/(name+'.json')).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def idx(r):return (r['experiment'],r['goal'],r['trial'])
def yaw(x,y):return abs((x-y+180.)%360.-180.)
def ov(g,r):return any(d<=2*r+1e-4 and a<=50.0001 for d,a in zip(g['old_distance_m'],g['old_angle']))
def stats(v):
    lo,hi=np.quantile(v[1:],[.025,.975])
    return [round(float(x),6) for x in (v[0],lo,hi)]
def score(r,anchors,refs,gal):
    a=r['actions'];n=len(a);stop=a[-1]==4
    assert n==r['steps'] and 1<=n<=500 and (n==500 or stop)
    assert all(i in (0,1,2,3) for i in a[:-1]) and a[-1] in range(5)
    assert stop==r['stop'] and stop!=r['timeout']
    p=np.array(r['poses_xzyaw']);d=np.array(r['distances_m'])
    assert len(d)==len(p)==n+1 and np.isfinite(p).all() and np.isfinite(d).all()
    assert np.max(abs(p[0]-anchors[r['start'],[0,2,3]]))<1e-4
    assert np.max(abs(p[-1]-np.array(r['final_pose'])[[0,2,3]]))<1e-4
    assert abs(d[0]-r['start_distance_m'])<1e-5 and abs(d[-1]-r['final_distance_m'])<1e-5
    if stop:assert np.max(abs(p[-1]-p[-2]))<1e-4
    b=yaw(p[:,2],anchors[r['goal'],3])
    assert d[0]>=.999999 and not (d[0]<=1 and b[0]<25)
    assert abs(b[-1]-r['final_angle_deg'])<1e-4
    h={}
    for radius,t in RADII:
        hit=(d<=radius)&(b<25)
        first=int(np.argmax(hit)) if hit.any() else None
        assert first==r['first_hit_'+t] and r['reach_'+t]==bool(hit.any())
        assert r['success_'+t]==bool(stop and hit[-1])
        h['arrive_'+t]=int(hit.any());h['correct_'+t]=int(stop and hit[-1])
    assert h['correct_1m']==r['success'] and h['arrive_1m']==r['entered_stop_zone']
    eps=yaw(p[-1,2],anchors[refs,3])
    assert np.max(abs(eps-r['final_train_angles_deg']))<1e-4
    zones=set(refs[(np.array(r['final_train_distances_m'])<=1)&(eps<25)])
    assert zones==set(r['final_train_zone_ids'])
    if not r['possible_overlap']:assert not (zones and h['correct_1m'])
    distances=r['start_train_distances_m'];j=list(refs).index(r['nearest_training'])
    alt=min((i for i in range(len(refs)) if i!=j),key=lambda i:abs(distances[i]-distances[j]))
    near=stop and refs[j] in zones
    old=stop and bool(zones);right=bool(h['correct_1m']);visit=bool(h['arrive_1m'])
    h.update(steps=n,first=r['first_hit_1m'] or -1,action=a[0],timeout=int(not stop),
        ended_outside=int(visit and (d[-1]>1. or b[-1]>=25)),
        arrived_before_500=int(visit and r['first_hit_1m']<500),
        timeout_inside=int(not stop and d[-1]<=1. and b[-1]<25),
        old=int(old),dual=int(right and old),exclusive=int(right and not old),
        wrong_old=int(old and not right),passed_old=int(visit and not right and old),
        passed_other=int(visit and not right and stop and not old),passed_timeout=int(visit and not stop),
        near=int(near),alternative=int(stop and refs[alt] in zones),
        availability_m=abs(distances[alt]-distances[j]),firststop=int(a[0]==4),
        opposite=int(stop and 'cross_goal' in r and gal[r['cross_goal']]['nearest_training'] in zones))
    return h

def loadroom(sc,base,data):
    with np.load(base/(sc+'.geometry.npz')) as z:
        anchors=z['poses'];refs=z['references']
    cal=read(base/(sc+'.calibration.json'))
    assert refs.tolist()==cal['references'] and len(refs)==(4 if sc=='FloorPlan201' else 5)
    gal={j['goal']:j for j in read(base/(sc+'.gallery.json'))}
    plan=read(base/(sc+'.native.jobs.json'))+read(base/(sc+'.expanded.jobs.json'))
    lookup={idx(j):j for j in plan};assert len(plan)==len(lookup)
    if sc=='FloorPlan201':assert 3372 not in set(gal)|set(refs)
    for g in gal.values():
        assert g['possible_overlap']==ov(g,1.)
        assert (g['group']=='known')==(g['goal'] in refs)
        assert g['nearest_training'] in refs
    for j in plan:
        assert j['scene']==sc and all(j[k]==v for k,v in gal[j['goal']].items())
        if 'cross_goal' in j:assert j['cross_goal'] in gal
    trials=Counter((j['experiment'],j['goal']) for j in plan)
    assert all(n==(50 if k=='known' else 10) for (k,g),n in trials.items())
    assert len({g for k,g in trials if k=='heldout'})==cal['heldout']
    datafiles=[[(base,'native.actor'),(base,'expanded.actor')],
               [(base,'native.mean'),(base,'control.mean'),(data,'expanded.mean')]]
    matches={}
    for m,files in enumerate(datafiles):
        seen=set()
        for root,tag in files:
            for r in rows(root/(sc+'.'+tag+'.jsonl')):
                k=idx(r);assert k in lookup and k not in seen
                assert r['method']==['actor','mean'][m] and all(r[f]==v for f,v in lookup[k].items())
                seen.add(k)
                y=score(r,anchors,refs,gal)
                if m==0:matches[k]=[y]
                else:
                    assert y['availability_m']==matches[k][0]['availability_m']
                    matches[k].append(y)
        assert seen==set(lookup),(sc,m,len(seen),len(lookup))
    return [(lookup[k],matches[k]) for k in sorted(lookup)]

def summary(pair):
    a,b=[t['correct_1m'] for t in pair]
    return int(a*b),int(a*(1-b)),int((1-a)*b),int((1-a)*(1-b))
def summarize(rr):
    out={}
    for m,mode in enumerate(MODES):
        r=[x[m] for j,x in rr]
        d={key:sum(t[key] for t in r) for key in r[0] if key not in ['steps','first','action','availability_m']}
        assert d['arrive_1m']==d['correct_1m']+d['passed_old']+d['passed_other']+d['passed_timeout']
        assert d['arrive_1m']==d['correct_1m']+d['ended_outside']+d['timeout_inside']
        d.update(n=len(r),steps=sum(t['steps'] for t in r),median_steps=float(np.median([t['steps'] for t in r])))
        out[mode]=d
    out['paired']=dict(zip(('both','sampled_only','mean_only','neither'),map(int,np.array([summary(x) for j,x in rr]).sum(0))))
    out['paired']['first_action_diff']=sum(x[0]['action']!=x[1]['action'] for j,x in rr)
    return out
def bootstrap(rr,metric,filter_group=False):
    """Cluster resampling with a shared set of paired draws. Trial weighting."""
    g=defaultdict(lambda:defaultdict(list))
    for j,x in rr:
        block=(j['scene'],j['group'] if filter_group else 'all')
        g[block][j['goal']].append([metric(y) for y in x])
    rng=np.random.default_rng(250031)
    res=np.zeros((4001,2));den=np.zeros(4001)
    for block,v in sorted(g.items()):
        arr=np.array([np.sum(y,0) for k,y in sorted(v.items())])
        res[0]+=arr.sum(0)
        # At a matched-distance restriction different goals contribute different
        # numbers of eligible starts. Resample denominators with numerators.
        n=np.array([len(y) for k,y in sorted(v.items())])
        den[0]+=sum(n)
        for t in range(0,4000,200):
            ix=rng.integers(len(v),size=(200,len(v)))
            res[t+1:t+201]+=arr[ix].sum(1);den[t+1:t+201]+=n[ix].sum(1)
    v=100*res/den[:,None]
    return dict(n=len(rr),sampled=stats(v[:,0]),mean=stats(v[:,1]),delta=stats(v[:,1]-v[:,0]))
def contrasts(rr):
    """Room-standardized contrasts; same 4,000 resamples as the v3 radius table."""
    output=[]
    for radius,t in RADII:
        for subset in (('all','disjoint','possible') if radius==1. else ('all','disjoint','possible','fixed_disjoint_1m','newly_disjoint')):
            groups=defaultdict(lambda:defaultdict(list))
            names=['correct_'+t,'arrive_'+t,'timeout']
            for j,p in rr:
                if subset=='fixed_disjoint_1m' and j['possible_overlap']:continue
                if subset=='newly_disjoint' and (not j['possible_overlap'] or ov(j,radius)):continue
                if subset in ('possible','disjoint') and ov(j,radius)!=(subset=='possible'):continue
                groups[(j['scene'],j['group'])][j['goal']].append([[y[name] for y in p] for name in names])
            raw={};rng=np.random.default_rng(19591204)
            for sc in ROOMS:
                for group in ('low','high'):
                    gg=groups[(sc,group)]
                    if not gg:continue
                    a=np.array([np.mean(x,axis=0) for _,x in sorted(gg.items())])
                    assert all(len(x)==10 for x in gg.values())
                    out=np.zeros((4001,3,2));out[0]=a.mean(0)
                    for k in range(0,4000,100):
                        ix=rng.integers(len(a),size=(100,len(a)))
                        out[1+k:101+k]=a[ix].mean(1)
                    raw[sc,group]=(len(a),out)
            common=[sc for sc in ROOMS if all((sc,g) in raw for g in ('low','high'))]
            if not common:continue
            for w in ('room_equal','pooled'):
                y={}
                for g in ('low','high'):
                    counts,values=zip(*(raw[sc,g] for sc in common))
                    y[g]=np.average(np.stack(values),axis=0,weights=counts if w=='pooled' else None)*100
                for i,name in enumerate(names):
                    if name=='timeout' and radius!=1:continue
                    row=dict(radius_m=radius,zone=subset,weight=w,rooms=len(common),metric=name)
                    for g in ('low','high'):
                        row[g+'_n']=sum(raw[sc,g][0] for sc in common)*10
                        for m,mode in enumerate(MODES):row[g+'_'+mode]=round(float(y[g][0,i,m]),6)
                    v=y['high'][:,i]-y['low'][:,i]
                    for label,arr in zip(['sampled','mean','interaction'],[v[:,0],v[:,1],v[:,1]-v[:,0]]):
                        for key,val in zip(['gap','lo','hi'],stats(arr)):row[label+'_'+key]=val
                    output.append(row)
    return output

def swaps(rr):
    rng=np.random.default_rng(25001204); draws=[]; detail={}
    for room in ROOMS:
        buf=defaultdict(list);both=defaultdict(list)
        for j,x in rr:
            if j['scene']!=room:continue
            buf[j['pair']].append([z['near']-z['opposite'] for z in x])
            both[j['pair'],j['trial']].append(j)
        for ab in both.values():
            a,b=ab
            assert a['goal']==b['cross_goal'] and b['goal']==a['cross_goal']
            assert a['seed']==b['seed'] and a['start']==b['start']
            assert a['nearest_training']!=b['nearest_training'] and not (a['possible_overlap'] or b['possible_overlap'])
        assert len(buf)==4 and all(len(z)==20 for z in buf.values())
        dif=np.array([np.mean(v,axis=0) for _,v in sorted(buf.items())])
        draws.append(np.vstack([dif.mean(0),dif[rng.integers(4,size=(10000,4))].mean(1)]))
        detail[room]=summarize([(j,x) for j,x in rr if j['scene']==room])
    v=100*np.mean(draws,axis=0)
    return dict(by_room=detail,sampled=stats(v[:,0]),mean=stats(v[:,1]),interaction=stats(v[:,1]-v[:,0]))

def analyze(allrows,out):
    out.mkdir(exist_ok=True,parents=True)
    panels={ex:[(j,x) for j,x in allrows if j['experiment']==ex] for ex in ('known','heldout','swap')}
    assert list(map(len,panels.values()))==[950,26900,320]
    rr=panels['heldout'];d={k:summarize(v) for k,v in panels.items()}
    assert d['heldout']['sampled']['correct_1m']==627 and d['heldout']['sampled']['arrive_1m']==826
    assert d['known']['mean']['correct_1m']==929 and d['known']['sampled']['correct_1m']==147
    d['paired_swap_preference']=swaps(panels['swap'])
    d['encoding_effects']={};d['attraction']={}
    cells=[];curves=[]
    for zone in ('all','possible','disjoint'):
        subset=[(j,x) for j,x in rr if zone=='all' or j['possible_overlap']==(zone=='possible')]
        for metric in ['correct_1m','arrive_1m','timeout','old','dual','exclusive','wrong_old']:
            d['encoding_effects'][zone+'/'+metric]=bootstrap(subset,lambda t:t[metric],True)
        if zone=='disjoint':
            for cond,ss in [('any',subset),('within_half_m',[(j,x) for j,x in subset if x[0]['availability_m']<=.5])]:
                d['attraction'][cond]=bootstrap(ss,lambda y:y['near']-y['alternative'],True)
        for sc in ['all']+ROOMS:
            for group in ('all','low','high'):
                sub=[(j,x) for j,x in subset if sc in ('all',j['scene']) and group in ('all',j['group'])]
                if not sub:continue
                s=summarize(sub)
                for m,mode in enumerate(MODES):
                    cells.append(dict(scene=sc,similarity=group,zone=zone,mode=mode,**s[mode],**s['paired']))
                    if sc!='all' or group!='all':continue
                    q=[x[m] for j,x in sub]
                    for t in BUDGETS:
                        curves.append(dict(zone=zone,mode=mode,budget=t,n=len(q),arrived=sum(0<=z['first']<=t for z in q),
                            correct=sum(z['correct_1m'] and z['steps']<=t for z in q),
                            stopped=sum(not z['timeout'] and z['steps']<=t for z in q),
                            no_stop=sum(z['timeout'] or z['steps']>t for z in q)))
    compact=[]
    for j,x in allrows:
        a={k:j[k] for k in ('experiment','scene','goal','group','trial','seed','start','possible_overlap','nearest_training','similarity')}
        a.update(pair=j.get('pair',''),cross_goal=j.get('cross_goal',''))
        for m,mode in enumerate(MODES):a.update({mode+'_'+k:v for k,v in x[m].items()})
        compact.append(a)
    table(out,'paired_trials',compact);table(out,'cells',cells);table(out,'budgets',curves)
    shrunk=[]
    for radius,tag in RADII:
        for m,mode in enumerate(MODES):
            for category,pred in [('at_radius',lambda j:not ov(j,radius)),
                                  ('fixed_1m',lambda j:not ov(j,1.)),
                                  ('newly_disjoint',lambda j:ov(j,1.) and not ov(j,radius))]:
                group=[p[m] for j,p in rr if pred(j)]
                hit=[x for x in group if x['correct_'+tag]]
                shrunk.append(dict(radius=radius,mode=mode,subset=category,n=len(group),correct=len(hit),
                    also_at_original_1m_training_reference=sum(t['old'] for t in hit)))
    table(out,'radius_composition',shrunk)
    table(out,'contrasts',contrasts(rr));dump(out,'summary',d)
    print('Matched native trials | n, arrival, correct STOP, timeout')
    for ex,rs in panels.items():
        for mode in MODES:
            z=d[ex][mode];print(ex,mode,*[z[k] for k in ('n','arrive_1m','correct_1m','timeout')])
    print('Mean minus sampled STOP, percentage points [estimate, lower, upper]')
    for z in ['all','possible','disjoint']:print(z,d['encoding_effects'][z+'/correct_1m']['delta'])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,default=HERE.parents[1]/'v3.0.0/evaluation')
    ap.add_argument('--data',type=Path,default=HERE)
    ap.add_argument('--out',type=Path,default=Path('recomputed-native'))
    args=ap.parse_args()
    if not __debug__:raise RuntimeError('Run without -O so all checks are active')
    descriptors=read(args.data/'trace_inventory.json')
    assert len(descriptors)==4 and sum(p['trials'] for p in descriptors.values())==26580
    for sc in ROOMS:
        name=sc+'.expanded.mean.jsonl.gz'
        assert hashlib.sha256((args.data/name).read_bytes()).hexdigest()==descriptors[name]['sha256']
    results=[]
    for sc in ROOMS:results.extend(loadroom(sc,args.baseline,args.data))
    analyze(results,args.out)
if __name__=='__main__':main()
