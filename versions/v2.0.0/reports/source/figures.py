"""Figures derived from real poses and material-condition camera pictures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
import numpy as np
from shapely import from_wkb
from shapely.affinity import affine_transform
from shapely.geometry import Point

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]

def route():
    r=json.loads((HERE/'illustrative_route.json').read_bytes())
    metadata=json.loads((HERE/'walk_coordinates.json').read_bytes())
    assert metadata['scene']==r['scene']
    scale=metadata['cell_size_m'];ox,oz=metadata['origin_xz_m']
    poly=affine_transform(from_wkb((HERE/'walk_boundary.wkb').read_bytes()),[scale,0,0,scale,ox,oz])
    with np.load(BASE/'evaluation'/(r['scene']+'.geometry.npz')) as g:
        poses=g['poses']; assigned=poses[r['goal']][[0,2,3]]; familiar=poses[r['nearest_training']][[0,2,3]]
    p=np.asarray(r['poses_xzyaw']); hit=r['first_hit_1m']
    assert all(poly.distance(Point(x,z))<=2*scale for x,z in p[:,:2])
    walked=np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).sum()
    assert r['reach_1m'] and not r['success'] and r['nearest_training'] in r['final_train_zone_ids'] and not r['possible_overlap']
    for lang in ['zh','en']:
        z=lang=='zh'
        plt.rcParams.update({'font.family':'Microsoft YaHei' if z else 'DejaVu Sans','axes.unicode_minus':False,'font.size':9,'pdf.fonttype':42})
        fig,(ax,b)=plt.subplots(1,2,figsize=(7.1,3.3),gridspec_kw={'width_ratios':[.9,1.1]},layout='constrained')
        for part in getattr(poly,'geoms',[poly]):
            x,y=part.exterior.xy;ax.fill(x,y,color='#eef2ef',ec='#71827f',lw=.7)
            for ring in part.interiors:
                x,y=ring.xy;ax.fill(x,y,color='white',ec='#71827f',lw=.7)
        ax.plot(*p[:hit+1,:2].T,color='#16727b',lw=2)
        ax.plot(*p[hit:,:2].T,color='#b85d39',lw=2)
        for (pose,color,marker,label) in [(p[0],'#16727b','o','起点' if z else 'Start'),(assigned,'#8560a4','*','新目标' if z else 'New goal'),(familiar,'#8c5929','D','旧目标' if z else 'Old goal'),(p[-1],'#b23933','X','实际停车' if z else 'Actual stop')]:
            ax.scatter(*pose[:2],marker=marker,c=color,s=75 if marker=='*' else 30,zorder=6,label=label,edgecolors='white',linewidths=.4)
            theta=np.deg2rad(pose[2]);ax.arrow(*pose[:2],.28*np.sin(theta),.28*np.cos(theta),width=.012,color=color,length_includes_head=True,head_width=.085,zorder=5)
        ax.set_aspect('equal',adjustable='box');ax.set_xlabel('x (m)');ax.set_ylabel('z (m)')
        ax.legend(loc='upper right',frameon=True,fontsize=7,handletextpad=.35)
        t=np.arange(len(p)); distances=np.array(r['distances_m']); angles=np.abs((p[:,2]-assigned[2]+180)%360-180)
        b.plot(t,distances,color='#16727b',lw=1.8,label='可行走距离' if z else 'Walkable distance')
        b.axhline(1,color='#16727b',ls=':',lw=.8)
        b.set(xlabel='环境步' if z else 'Environment step',ylabel='距新目标距离 (m)' if z else 'Distance to new goal (m)',ylim=(0,max(distances)*1.15))
        other=b.twinx()
        other.step(t,angles,where='post',color='#986136',alpha=.82,lw=1.2)
        other.axhline(25,color='#986136',ls=':',lw=.8);other.set_ylabel('朝向误差 (°)' if z else 'Heading error (°)',color='#855627')
        b.axvline(hit,color='#67747c',ls='--',lw=1)
        b.text(hit-1,b.get_ylim()[1]*.95,'首次到达' if z else 'First arrival',va='top',ha='right',size=8)
        b.spines['top'].set_visible(False);other.spines['top'].set_visible(False)
        fig.savefig(HERE/f'route_{lang}.pdf',bbox_inches='tight');plt.close(fig)
    print('example',r['scene'],r['goal'],r['trial'],hit,len(p)-1,walked)

def training_curve():
    import csv
    rows=list(csv.DictReader((BASE/'training_records/online_rounds.csv').open()))
    end=np.array([int(r['round']) for r in rows]); s=np.array([float(r['successes']) for r in rows]);n=np.array([float(r['completed_episodes']) for r in rows])
    bins=np.arange(0,len(end),50); y=np.add.reduceat(s,bins)/np.add.reduceat(n,bins)*100
    k=np.array([float(r['post_update_mixed_kl']) for r in rows]); xs=end[np.minimum(bins+49,len(end)-1)]
    kr=[k[i:i+50].mean() for i in bins]
    for z,lang in [(True,'zh'),(False,'en')]:
        plt.rcParams.update({'font.family':'Microsoft YaHei' if z else 'DejaVu Sans','axes.unicode_minus':False,'font.size':9,'pdf.fonttype':42})
        fig,(a,b)=plt.subplots(1,2,figsize=(7.0,2.15),layout='constrained')
        a.plot(xs,y,color='#145e68',lw=1.6);a.set_ylim(0,101);a.set_ylabel('在线成功率 (%)' if z else 'Online success (%)')
        b.plot(xs,kr,color='#90582f',lw=1.6);b.axhline(.2,color='#555',ls='--',lw=.9)
        b.set_ylabel('逐维平均编码 KL' if z else 'Mean latent KL per dimension')
        for ax in (a,b):
            ax.set_xlabel('训练轮次' if z else 'Training round');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
        fig.savefig(HERE/f'training_curve_{lang}.pdf',bbox_inches='tight');plt.close(fig)

if __name__=='__main__':
    route()
    training_curve()
