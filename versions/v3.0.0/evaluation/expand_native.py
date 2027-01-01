"""Outcome-blind expansion of full-native held-out tests, resumable by stable trial key."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from prepare import HERE,ROOT,read,write,positions,yaw
from native_eval import evaluate
from vusfa.env.fine_native import NativeFineService
from grid_engine import load_model
from vusfa.vision import FrozenResNet50

def plan(scene,rec):
    existing=read(HERE/(scene+'.native.jobs.json'))
    omit={j['goal'] for j in existing if j['experiment']=='heldout'}
    gallery=read(HERE/(scene+'.gallery.json'))
    idx=int(scene[9:])
    rng=np.random.default_rng(np.random.SeedSequence([20261204,idx,1345]))
    cells={}
    for group in ['high','low']:
        for ov in [False,True]:
            g=[r for r in gallery if r['group']==group and r['possible_overlap']==ov and r['goal'] not in omit]
            cells[group,ov]=[g[i] for i in rng.permutation(len(g))]
    order=[]
    while any(cells.values()):
        for key in cells:
            if cells[key]:order.append(cells[key].pop())
    d=np.load(HERE/(scene+'.distances.npy'))
    p=positions(scene,rec); states=np.arange(len(p))
    jobs=[]
    for orderid,g in enumerate(order):
        target=g['goal']
        rg=np.random.default_rng(np.random.SeedSequence([20261204,idx,target,0]))
        gd=d[states//24,target//24]
        valid=states[(gd>=1)&~((gd<=1)&(yaw(p[:,3],p[target,3])<25))]
        starts=rg.choice(valid,size=10,replace=False)
        for trial,start in enumerate(starts):
            jobs.append({**g,'scene':scene,'experiment':'heldout','trial':trial,'start':int(start),
                         'seed':int(rg.integers(0,2**32)),'protocol':'native','expansion_target_order':orderid})
    return jobs

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--scene',nargs='*')
    ap.add_argument('--goals-per-room',type=int,default=0,help='zero registers all; positive cap evaluates a fixed prefix; use -1 to run every image')
    ap.add_argument('--batch',type=int,default=80)
    ap.add_argument('--first-goal',type=int,default=0)
    ap.add_argument('--tail-file',action='store_true')
    a=ap.parse_args()
    catalog=read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms']
    torch.set_num_threads(2)
    if a.goals_per_room:
        model=load_model(); vis=FrozenResNet50(read(ROOT/'experiments/four_room_single/config.json')['vision_weights'],device='cuda')
    for scene,rec in catalog.items():
        if a.scene and scene not in a.scene:continue
        out=HERE/(scene+'.expanded.jobs.json'); jobs=plan(scene,rec)
        if out.exists():assert read(out)==jobs
        else:write(out,jobs)
        if not a.goals_per_room:continue
        if a.goals_per_room>0:jobs=jobs[:10*a.goals_per_room]
        jobs=[j for j in jobs if j['expansion_target_order']>=a.first_goal]
        dest=HERE/(scene+('.expanded.tail.actor.jsonl' if a.tail_file else '.expanded.actor.jsonl'))
        seen=set()
        if dest.exists():
            import json
            with dest.open(encoding='utf-8') as f:seen={(r['goal'],r['trial']) for r in map(json.loads,f)}
        jobs=[j for j in jobs if (j['goal'],j['trial']) not in seen]
        from contextlib import closing
        # Keep one hidden native Player alive across committed evaluation batches.
        with closing(NativeFineService(scene)), dest.open('a',encoding='utf8') as f:
            for offset in range(0,len(jobs),a.batch):evaluate(model,vis,scene,rec,jobs[offset:offset+a.batch],'actor',f)


