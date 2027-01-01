"""Draw the two paired comparison plots from native summary tables."""
from pathlib import Path
import csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
r=Path(__file__).resolve().parent
db=Path(sys.argv[1]) if len(sys.argv)>1 else r.parents[1]/'familiar/checks'
def lines(n):return list(csv.DictReader((db/(n+'.csv')).open(encoding='utf-8-sig')))
gaps=lines('contrasts');b=lines('budgets')
ink='#183744';clr=['#A74820','#00695F']
for lang in ['zh','en']:
    z=lang=='zh'
    def t(a,b):return b if z else a
    plt.rcParams.update({'font.family':'Microsoft YaHei' if z else 'Arial','font.size':10.2,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'axes.unicode_minus':False,'pdf.fonttype':42})
    labels=[t('Sampled','双端采样'),t('Mean','双端均值')]
    fig,ax=plt.subplots(figsize=(7.3,2.45))
    styles=['o','D']
    sel=[next(d for d in gaps if d['zone']==k and d['weight']=='room_equal' and d['metric']=='correct_1m') for k in ['all','possible','disjoint']]
    maxx=max(float(d[m+'_hi']) for d in sel for m in ('mean','sampled'))
    ax.set_xlim(-1.2,maxx+2.45);ax.set_ylim(-.52,2.7)
    ax.axvline(0,color='#708B9A',lw=.8);ax.grid(axis='x',lw=.45,color='#D6E0E1')
    for m,mode in enumerate(('sampled','mean')):
        for i,d in enumerate(sel):
            y=2-i+.15-.3*m
            mid,lo,hi=[float(d[mode+'_'+c]) for c in ['gap','lo','hi']]
            ax.errorbar(mid,y,xerr=[[mid-lo],[hi-mid]],color=clr[m],marker=styles[m],linestyle='none',capsize=3,ms=5,lw=1.6,label=labels[m] if not i else None)
            ax.text(hi+.21,y,f'{mid:+.2f}',color=clr[m],va='center',size=9.7)
    ax.set_yticks([2,1,0],[t('All','全部目标'),t('Possible overlap','可能重叠'),t('Disjoint','确定不重叠')]);ax.tick_params(length=0)
    ax.legend(loc='upper right',frameon=False,ncol=2,fontsize=9.2,bbox_to_anchor=(1.,1.10))
    ax.set_xlabel(t('High minus low similarity in correct STOP rate (percentage points)','正确停车率高相似组减低相似组（百分点）'),labelpad=6)
    fig.savefig(r/('contrast_'+lang+'.pdf'),bbox_inches='tight',pad_inches=.08);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.3,2.55),gridspec_kw={'wspace':.31})
    for ia,k in enumerate(('all','disjoint')):
        ax=axes[ia]
        for im,mode in enumerate(('sampled','mean')):
            rr=[u for u in b if u['mode']==mode and u['zone']==k and int(u['budget'])>=5]
            for met,ls in [('arrived','--'),('correct','-')]:
                x=[int(u['budget']) for u in rr];y=[100*int(u[met])/int(u['n']) for u in rr]
                name=labels[im]+t(' visit','到达') if met=='arrived' else labels[im]+t(' STOP','停车')
                ax.plot(x,y,color=clr[im],lw=1.7,linestyle=ls,marker=styles[im],ms=3,label=name)
        ax.set_xscale('log')
        ax.set_title([t('All novel goals','全部新目标'),t('Disjoint goals','确定不重叠的新目标')][ia],fontsize=10.8)
        ax.set_xticks([5,10,20,50,100,250,500],['5','10','20','50','100','250','500'])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
        ax.set_ylim(bottom=-.16)
        ax.minorticks_off();ax.tick_params(length=0,labelsize=9.3);ax.grid(axis='y',lw=.5,color='#CDDCDD')
        ax.set_xlabel(t('Actions available','可用动作步数'))
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=9.2,bbox_to_anchor=(.505,-.25))
    fig.savefig(r/('prefix_'+lang+'.pdf'),bbox_inches='tight',pad_inches=.08);plt.close(fig)
