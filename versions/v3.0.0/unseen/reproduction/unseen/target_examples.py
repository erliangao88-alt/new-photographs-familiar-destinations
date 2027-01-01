"""Compose original target photos for four registered cross-layout matches."""
import os
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from prepare_unseen import ROOT,HERE,read

out=HERE/'export'
sheet=Image.new('RGB',(3*226+12,4*254+12),'white')
draw=ImageDraw.Draw(sheet)
font=ImageFont.truetype(os.environ.get('VUSFA_FIGURE_FONT','arial.ttf'),14)
catalog=read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms']
for row,(old,new1,new2) in enumerate([(1,2,3),(201,202,203),(301,302,303),(401,402,403)]):
    old,new1,new2=[f'FloorPlan{k}' for k in (old,new1,new2)]
    left,right=[read(HERE/(n+'.native.jobs.json')) for n in (new1,new2)]
    common={j['old_goal'] for j in left}&{j['old_goal'] for j in right}
    # Prefer an available high pair, then choose the smallest older anchor ID.
    j=min([j for j in left if j['old_goal'] in common],key=lambda j:(j['group']!='high',j['old_goal']))
    k=next(r for r in right if r['old_goal']==j['old_goal'])
    anchor=j['old_goal']
    oldrgb=np.load(Path(catalog[old]['anchors'])/(old+'.rgb.npy'),mmap_mode='r')
    tiles=[(Image.fromarray(oldrgb[anchor]),f"{old} / {anchor} / {j['old_similarity']:.3f}"),
           (Image.open(out/'goals'/new1/(str(j['goal'])+'.png')),f"{new1} / {j['goal']} / {j['similarity']:.3f}"),
           (Image.open(out/'goals'/new2/(str(k['goal'])+'.png')),f"{new2} / {k['goal']} / {k['similarity']:.3f}")]
    for col,(img,caption) in enumerate(tiles):
        x,y=6+226*col,6+254*row
        sheet.paste(img,(x,y)); draw.text((x,y+227),caption,fill='black',font=font)
sheet.save(out/'target_examples.jpg',quality=92)
