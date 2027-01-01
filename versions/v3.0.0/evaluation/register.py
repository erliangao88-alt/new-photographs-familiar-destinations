"""Preselect blind-to-outcome jobs for native and cardinal graph navigation."""
import numpy as np
from prepare import HERE, ROOT, read, write, yaw, positions
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

def cardinal_distance(scene,rec):
    with np.load(rec['cardinal']) as v:
        trans=v['transitions']; cells=np.arange(len(trans))//4
        target=trans[:,:2].reshape(-1)//4
        src=np.repeat(cells,2); keep=src!=target
        a=coo_matrix((np.ones(keep.sum()),(src[keep],target[keep])),shape=(len(cells)//4,len(cells)//4)).tocsr()
        d=shortest_path(a,directed=False,unweighted=True)*.25
        assert np.isfinite(d).all()
        return d

def register(scene,rec):
    index=int(scene[9:])
    gallery=read(HERE/(scene+'.gallery.json'))
    p=positions(scene,rec); d=np.load(HERE/(scene+'.distances.npy'))
    dom=np.arange(len(p))
    groups={}
    for g in gallery:
        if g['group']!='known':
            groups.setdefault((g['group'],g['possible_overlap']),[]).append(g)
    rng=np.random.default_rng(381205+index)
    # Balanced native sample: two target images per available similarity x overlap cell.
    picked=[s for kk in sorted(groups) for s in rng.choice(groups[kk],size=min(2,len(groups[kk])),replace=False)]
    # Controlled swaps: within each similarity stratum, select 2 non-overlapping image pairs.
    pairs=[]
    for cls in ('high','low'):
        arr=[g for g in gallery if g['group']==cls and not g['possible_overlap']]
        choices=[]
        if len(arr)<2:continue
        for i in rng.permutation(len(arr)):
            g=arr[i]
            for j in rng.permutation(len(arr)):
                h=arr[j]
                if i==j or h['nearest_training']==g['nearest_training']:continue
                if d[g['goal']//24,h['goal']//24]<=2.0001 and yaw(p[g['goal'],3],p[h['goal'],3])<=50.0001:continue
                if any(g['goal'] in [v['goal'] for v in pair] or h['goal'] in [v['goal'] for v in pair] for pair in choices):continue
                choices.append((g,h));break
            if len(choices)>=2:break
        pairs+=choices
    def draw(g,num,tech,dist,starts,experiment):
        gi=g['goal']; rg=np.random.default_rng(np.random.SeedSequence([20261204,index,gi,0 if tech=='native' else 1]))
        valid=starts[(dist[starts//24,gi//24]>=1.)&~((dist[starts//24,gi//24]<=1)&(yaw(p[starts,3],p[gi,3])<=25))]
        for t,s in enumerate(rg.choice(valid,size=num,replace=False)):
            yield {**g,'scene':scene,'experiment':experiment,'trial':t,'start':int(s),'seed':int(rg.integers(0,2**32)),'protocol':tech}
    dg=cardinal_distance(scene,rec)
    for tech,dist,starts in [('native',d,dom),('cardinal',dg,dom[::6])]:
        jobs=[]
        for g in gallery:
            if g['group']=='known':
                jobs.extend(draw(g,50,tech,dist,starts,'known'))
            elif tech=='cardinal' or g in picked:
                jobs.extend(draw(g,10,tech,dist,starts,'heldout'))
        for ix,(g,h) in enumerate(pairs):
            rg=np.random.default_rng(np.random.SeedSequence([20261204,index,187,ix,0 if tech=='native' else 1]))
            valid=starts.copy()
            for k in [g,h]:
                gd=dist[valid//24,k['goal']//24]
                valid=valid[(gd>=1.)&~((gd<=1)&(yaw(p[valid,3],p[k['goal'],3])<=25))]
            if len(valid)==0:continue
            for t,s in enumerate(rg.choice(valid,size=min(10,len(valid)),replace=False)):
                seed=int(rg.integers(0,2**32))
                for a,b in [(g,h),(h,g)]:
                    jobs.append({**a,'scene':scene,'experiment':'swap','pair':ix,'cross_goal':b['goal'],'trial':t,'start':int(s),'seed':seed,'protocol':tech})
        write(HERE/(scene+'.'+tech+'.jobs.json'),jobs)
    print(scene,'strata',[(k,len(v)) for k,v in groups.items()],'native goals',len(picked),'pairs',len(pairs))

if __name__=='__main__':
    for scene,rec in read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms'].items():register(scene,rec)
