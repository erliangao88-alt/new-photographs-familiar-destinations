"""Verify result integrity and compute within-room paired bootstrap intervals."""
from pathlib import Path
import sys, hashlib, itertools, json, gzip, csv, argparse
import numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent
E=H.parent/'evaluation'
SCENES=['FloorPlan1','FloorPlan201','FloorPlan301','FloorPlan401']
CONDITIONS=['original','target','background','stale']
def write_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def data(mode,limit):
    rows=[]
    for scene in SCENES:
        if mode=='cardinal':files=[H/(scene+'.cardinal.episodes.jsonl.gz')]
        else: files=list((H/'native_verified').glob(scene+'.native.*.jsonl'))
        for path in files:
            fopen=gzip.open if path.suffix=='.gz' else open
            with fopen(path,'rt',encoding='utf8') as f:
                rows.extend(x for x in (json.loads(l) for l in f) if x['trial']<limit)
    # The V3 reference panel also determines which other training zones count
    # as a wrong destination. None of the four requested goals changed.
    f=H.parent/'freeze.json'
    if f.exists():
        active=json.loads(f.read_bytes())['evaluation_reference_indices']
        for r in rows:
            j=SCENES.index(r['scene'])
            ref=json.loads((E/(r['scene']+'.calibration.json')).read_bytes())['references']
            keep=[i for i in range(5) if 5*j+i in active]
            ref=[ref[i] for i in keep] if len(ref)==5 else ref
            assert len(ref)==len(keep) and r['goal'] in ref and r['nearest_training'] in ref
            r['final_train_zone_ids']=[p for p in r['final_train_zone_ids'] if p in ref]
            for key in ('old_distance_m','old_angle','final_train_distances_m','final_train_angles_deg'):
                if key in r and len(r[key])==5:
                    r[key]=[r[key][i] for i in keep]
    return rows
def examine(rows,count):
    groups={}
    for r in rows:
        key=(r['scene'],r['condition'],r['trial'])
        assert key not in groups;groups[key]=r
        assert r['success']==r['success_1m'] and not(r['success'] and not r['reach_1m'])
        assert r['timeout'] == (len(r['actions'])==500 and r['actions'][-1]!=4)
        assert r['stop'] == (r['actions'][-1]==4) and r['start_distance_m']>=1.

    assert len(groups)==count*4*4
    for s,t in itertools.product(SCENES,range(count)):
        vals=[groups[s,m,t] for m in CONDITIONS]
        assert len({(r['start'],r['seed'],r['goal']) for r in vals})==1
    return groups
def summary(protocol,groups,count):
    totals=[];effects=[]
    for scene_set in [[s] for s in SCENES]+[SCENES]:
        scene=scene_set[0] if len(scene_set)==1 else 'all'
        arrays={}
        for c in CONDITIONS:
            cases=[groups[s,c,i] for s in scene_set for i in range(count)]
            arrays[c]=np.array([[r['reach_1m'],r['success'],r['stop'] and not r['success'],r['timeout']] for r in cases],int).reshape(len(scene_set),count,4)
            totals.append(dict(protocol=protocol,scene=scene,condition=c,n=len(cases),reach=sum(r['reach_1m'] for r in cases),correct_stop=sum(r['success'] for r in cases),wrong_stop=sum(r['stop'] and not r['success'] for r in cases),timeout=sum(r['timeout'] for r in cases),reach_without_correct_stop=sum(r['reach_1m'] and not r['success'] for r in cases),wrong_stop_at_other_known=sum(r['stop'] and not r['success'] and bool(r['final_train_zone_ids']) for r in cases),mean_steps=float(np.mean([r['steps'] for r in cases]))))
        for x,y in [('target','original'),('background','original'),('stale','original'),('target','stale')]:
            delta=arrays[x]-arrays[y]
            rng=np.random.default_rng(11201959)
            ix=rng.integers(count,size=(10000,len(scene_set),count))
            sims=delta[np.arange(len(scene_set))[None,:,None],ix].mean(axis=(1,2))
            for k,metric in enumerate(['reach','correct_stop','wrong_stop','timeout']):
                d=delta[:,:,k];ci=np.quantile(sims[:,k],[.025,.975])
                effects.append(dict(protocol=protocol,scene=scene,comparison=x+' minus '+y,metric=metric,n_pairs=d.size,gains=int((d>0).sum()),losses=int((d<0).sum()),paired_delta_pp=round(100*d.mean(),3),ci_low_pp=round(100*ci[0],3),ci_high_pp=round(100*ci[1],3)))
    return totals,effects
def panel():
    colw=228;head=34;rowh=254
    canvas=Image.new('RGB',(colw*3,head+rowh*4),'white')
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    for j,name in enumerate(['Original goal photo','Target material changed','Background material changed']):
        draw.text((j*colw+4,8),name,font=font,fill='black')
    for i,scene in enumerate(SCENES):
        rec=json.loads((H/(scene+'.original.json')).read_bytes())
        for j,c in enumerate(CONDITIONS[:3]):
            im=Image.open(H/(scene+'.'+c+'.goal.png'))
            canvas.paste(im,(j*colw,head+i*rowh))
        draw.text((4,head+i*rowh+226),scene+'    '+rec['target'].split('|')[0]+'  /  '+rec['background'].split('|')[0],font=font,fill='black')
    canvas.save(H/'goal_photos.png')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--native-count',type=int,default=50);ap.add_argument('--cardinal-only',action='store_true')
    args=ap.parse_args();tot=[];diff=[]
    for tech,n in [('cardinal',50)]+([] if args.cardinal_only else [('native',args.native_count)]):
        rows=data(tech,n)
        t,d=summary(tech,examine(rows,n),n);tot+=t;diff+=d
    suffix='.cardinal' if args.cardinal_only else ('.first10' if args.native_count!=50 else '')
    write_csv(H/('outcomes'+suffix+'.csv'),tot);write_csv(H/('paired_effects'+suffix+'.csv'),diff)
    panel()
    for row in tot:
        if row['scene']=='all':print(row)

