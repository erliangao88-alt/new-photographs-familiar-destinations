"""Plot the within-room high-versus-low similarity contrast."""
from pathlib import Path
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(path):
    here=Path(__file__).resolve().parent
    primary=json.loads(path.read_bytes())['room_equal_population_weighted_high_minus_low']
    ca=json.loads((here.parents[1]/'evaluation/cardinal.actor.summary.json').read_bytes())['room_equal_goal_cluster_bootstrap']
    native=[primary['success_1m/'+s] for s in ['all','disjoint']]
    grid=[ca['heldout/'+s+'/high_minus_low/success_1m'] for s in ['all','disjoint']]
    for z,l in [(True,'zh'),(False,'en')]:
        plt.rcParams.update({'font.family':'Microsoft YaHei' if z else 'DejaVu Sans','axes.unicode_minus':False,'pdf.fonttype':42,'font.size':9})
        fig,ax=plt.subplots(figsize=(7.,2.6),layout='constrained')
        groups=[[dict(estimate_pp=13.72),dict(estimate_pp=.54)],native,grid]
        for i,pair in enumerate(groups):
            ys=[2-i+.095,2-i-.095];v=[v['estimate_pp'] for v in pair]
            for j,(x,y,rr) in enumerate(zip(v,ys,pair)):
                color=['#17666a','#a25731'][j]; mark=['o','D'][j]
                if 'ci95_pp' in rr:
                    lb,ub=rr['ci95_pp'];ax.hlines(y,lb,ub,color=color,lw=1.4)
                ax.scatter(x,y,marker=mark,color=color,s=34,zorder=3,label=(('全体目标','评分区分离') if z else ('All goals','Disjoint zones'))[j] if i==0 else None)
                ax.text(x,y+(.13 if j==0 else -.13),f'{x:+.2f}',ha='center',va='center',fontsize=8,color=color)
        ax.set_yticks([2,1,0],['单厨房（早期实验）','四房间 · 原生 15°','四房间 · 四朝向 90°'] if z else ['Single kitchen (earlier study)','Four rooms · native 15°','Four rooms · cardinal 90°'])
        ax.set_ylim(-.55,2.55);ax.axvline(0,c='#65727a',ls=':',lw=1)
        ax.set_xlabel('高减低的正确停车率差（百分点）' if z else 'Correct-stop rate, high minus low similarity (percentage points)')
        ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.legend(loc='center right',frameon=False,fontsize=8)
        fig.savefig(here/f'proximity_{l}.pdf',bbox_inches='tight');plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('summary',type=Path);main(p.parse_args().summary)
