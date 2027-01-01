"""Independent geometry, raw-rollout and matched image-swap audit."""
import argparse
import collections
import numpy as np
from prepare import HERE,ROOT,read,write,positions,yaw
from register import cardinal_distance
from analyze import readrows,clustered_ci,SCENES,summarize

def run(protocol,method):
    catalog=read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms']
    results={}; goals=[]; swap={}; totals=collections.Counter(); omitted=[]
    margins=[]; samples=[]
    for scene in SCENES:
        rec=catalog[scene]
        prefix='native' if protocol=='native_census' else protocol
        path=HERE/(scene+'.'+prefix+'.'+method+('.jsonl.gz' if protocol=='cardinal' else '.jsonl'))
        if not path.exists():continue
        p=positions(scene,rec); ids=np.arange(len(p)); refs=np.asarray(read(HERE/(scene+'.calibration.json'))['references'])
        field=np.load(HERE/(scene+'.distances.npy')); grid=cardinal_distance(scene,rec)
        geom={}
        for desc,dist,states in [('native_anchor',field,ids),('cardinal_states',grid,ids[::6])]:
            cache={}
            for rad in (1.,.5,.25):
                old=(dist[states[:,None]//24,refs[None,:]//24]<=rad)&(yaw(p[states,None,3],p[None,refs,3])<25)
                cache[rad]=old.any(axis=1)
            for g in read(HERE/(scene+'.gallery.json')):
                gi=g['goal']; k=geom.setdefault(gi,{})
                for rad,mask in cache.items():
                    curr=(dist[states//24,gi//24]<=rad)&(yaw(p[states,3],p[gi,3])<25)
                    k[desc+str(rad)]=bool(np.any(mask&curr))
        gallery=read(HERE/(scene+'.gallery.json'))
        results[scene]={'heldout_goals':sum(g['group']!='known' for g in gallery)}
        for condition in ['native_anchor1.0','cardinal_states1.0']:
            results[scene][condition]=sum(geom[g['goal']][condition] for g in gallery if g['group']!='known')
        results[scene]['possible_training_overlap']=sum(g['possible_overlap'] for g in gallery if g['group']!='known')
        pairs=collections.defaultdict(list)
        roomrows=list(readrows(path))
        if protocol=='native_census' and method=='actor':
            ext=HERE/(scene+'.expanded.actor.jsonl')
            # Raw expanded tiers are considered for geometry checking; estimates remain separated by sampling design.
            roomrows.extend(readrows(ext))
        for r in roomrows:
            if protocol=='cardinal':
                trace=p[r['state_ids']][:,[0,2,3]]
                d=grid[np.asarray(r['state_ids'])//24,r['goal']//24]
            else:
                trace=np.array(r['poses_xzyaw']);d=np.array(r['distances_m'])
            h=yaw(trace[:,2],p[r['goal'],3])
            margins.append(float(np.min(np.abs(h-25))))
            assert r['reach_1m']==bool(((d<=1.)&(h<25)).any())
            assert r['success']==bool(r['stop'] and d[-1]<=1 and h[-1]<25)
            assert (r['stop']+r['timeout'])==1 and r['steps']<=500 and r['actions'][-1]==4 if r['stop'] else r['steps']==500
            assert len(trace)==r['steps']+1 and r['start_distance_m']>=1.-1e-6
            for c in (.5,.25):
                k='0p5m' if c==.5 else '0p25m'
                assert r['success_'+k]==bool(r['stop'] and d[-1]<=c and h[-1]<25)
            totals['episodes']+=1; totals['decisions']+=r['steps'];totals['timeout']+=r['timeout']
            if r['experiment']=='heldout':
                goals.append({**{k:r[k] for k in ['goal','scene','group','success_1m','success_0p5m','success_0p25m','possible_overlap']},**geom[r['goal']]})
            if r['experiment']=='swap':pairs[r['pair'],r['trial']].append((r,trace))
        for key,rr in pairs.items():
            if len(rr)!=2:continue
            (a,ta),(b,tb)=rr
            assert a['seed']==b['seed'] and a['start']==b['start'] and a['cross_goal']==b['goal']
            for x,xt,y,yt in [(a,ta,b,tb),(b,tb,a,ta)]:
                count=min(len(xt),len(yt))
                diverge=np.flatnonzero((np.abs(xt[:count]-yt[:count])>.0001).any(axis=1))
                samples.append(dict(scene=scene,pair=x['pair'],goal=x['goal'],group=x['group'],n=1,
                    image_nearest=int(x['stop'] and x['nearest_training'] in x['final_train_zone_ids']),
                    alternate_nearest=int(x['stop'] and y['nearest_training'] in x['final_train_zone_ids']),
                    changed_first_action=int(x['actions'][0]!=y['actions'][0]),
                    changed_sequence=int(x['actions']!=y['actions']),
                    changed_endpoint=int(not np.allclose(xt[-1],yt[-1],atol=.0001)),
                    changed_route=int(bool(len(diverge)) or len(xt)!=len(yt)),
                    success=int(x['success']),cross=int(x['cross_stop'])))
    comparisons={}
    for rad,k in [(1.,'success_1m'),(.5,'success_0p5m'),(.25,'success_0p25m')]:
        for how in ('native_anchor','cardinal_states'):
            no_overlap=[g for g in goals if not g[how+str(rad)]]
            comparisons[k+'/'+how+'_without_verified_overlap']={'n':len(no_overlap),**clustered_ci(no_overlap,k)}
    for group in ['all','low','high']:
        s=[r for r in samples if group=='all' or r['group']==group]
        swap[group]={'arms':len(s),**{k:sum(r[k] for r in s) for k in ('image_nearest','alternate_nearest','changed_first_action','changed_sequence','changed_endpoint','changed_route','success','cross')},
            'instructed_visual_nearest_minus_alternate_visual_nearest_pp':clustered_ci(s,'image_nearest','alternate_nearest',unit='pair',stratify=None)}
    write(HERE/(protocol+'.'+method+'.audit.json'),dict(geometry=results,strict25_min_margin_deg=min(margins,default=None),geometry_sensitivity=comparisons,swaps=swap,QA=dict(totals)))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('protocol',nargs='*',default=['cardinal','native'])
    args=ap.parse_args()
    for mode in args.protocol:
        for method in (('actor',) if mode=='native_census' else ('actor','sf')):run(mode,method)

