from pathlib import Path
from collections import defaultdict
import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
h=Path(__file__).resolve().parent
data=h.parent.parent/'evaluation'
if not data.exists():data=h.parent.parent/'evaluation'
choices=[]
for file in sorted(data.glob('*.control.mean.jsonl')):
    trials=defaultdict(list);room=file.name.split('.')[0]
    geo=np.load(data/(room+'.geometry.npz'));p=geo['poses']
    for t in map(json.loads,file.open()):
        if t['experiment']=='swap':trials[t['pair'],t['trial']].append(t)
    for k,g in trials.items():
        a,b=sorted(g,key=lambda v:v['goal'])
        if all(z['stop'] and z['final_train_zone_ids']==[z['nearest_training']] and not z['success'] and z['steps']<100 for z in g):
            points=[a['poses_xzyaw'][0][:2]]
            for z in [a,b]:points.extend([z['poses_xzyaw'][-1][:2],p[z['goal'],[0,2]],p[z['nearest_training'],[0,2]]])
            pts=np.array(points);dist=np.linalg.norm(pts[None,:]-pts[:,None],axis=-1)
            v=np.min(dist+10*np.eye(len(pts)))
            choices.append((v,room,k,a,b))
v,room,k,a,b=max(choices,key=lambda q:q[0])
print(len(choices),v,room,k,[(t['goal'],t['nearest_training'],t['final_distance_m'],t['steps'],t['start'],t['trial'],t['final_train_zone_ids']) for t in [a,b]])
p=np.load(data/(room+'.geometry.npz'))['poses']
for l in ('zh','en'):
    cn=l=='zh'
    plt.rcParams.update({'font.family':'Microsoft YaHei' if cn else 'Arial','font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False})
    fig,axs=plt.subplots(1,2,figsize=(7.4,2.72))
    col=['#087969','#C4532C']
    for i,(t,ax) in enumerate(zip([a,b],axs)):
        pts=np.array(t['poses_xzyaw'])[:,:2];a0=p[t['goal'],[0,2]];b0=p[t['nearest_training'],[0,2]]
        ax.scatter(p[::24,0],p[::24,2],s=13,marker='s',c='#DCE7E7',edgecolors='none')
        ax.plot(*pts.T,color=col[i],lw=2.1)
        ax.scatter(*pts[0],s=42,marker='o',c='#1c3848',edgecolors='white',zorder=4)
        ax.scatter(*pts[-1],s=62,marker='s',c=col[i],edgecolors='white',zorder=4)
        ax.scatter(*a0,s=100,marker='*',c='#AE3A27',zorder=4)
        ax.scatter(*b0,s=66,marker='D',c='white',edgecolors='#153951',lw=1.6,zorder=4)
        ax.set_aspect('equal');ax.set_axis_off();ax.margins(.10)
        ax.set_title((f"新目标 {t['goal']}    旧目标 {t['nearest_training']}" if cn else f"Request {t['goal']}     Old goal {t['nearest_training']}"),fontsize=10,color='#153951')
    items=[('o','#1c3848','起点','Start'),('*','#AE3A27','新目标','Request'),('D','white','视觉最相似的旧目标','Most similar old goal'),('s','#788D95','实际停车点','Actual STOP')]
    fig.legend([Line2D([0],[0],marker=m,mfc=f,mec='#173849' if m=='D' else f,ms=9 if m=='*' else 7,ls='None') for m,f,*_ in items],[it[2 if cn else 3] for it in items],frameon=False,ncol=4,loc='lower center',handletextpad=.2,columnspacing=1.6)
    fig.subplots_adjust(left=.02,right=.98,top=.865,bottom=.19,wspace=.03)
    fig.savefig(h/f'example_{l}.pdf',bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
