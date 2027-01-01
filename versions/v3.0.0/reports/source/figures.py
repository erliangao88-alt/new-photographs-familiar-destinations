from pathlib import Path
import numpy as np, csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
p=Path(__file__).resolve().parent
r=p.parent.parent
evaldir=r/'evaluation'
def read(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig')))
data=read(r/'training/records/online_rounds.csv')
def arr(k):return np.array([float(x[k]) for x in data]).reshape(-1,50)
rows=read(evaldir/'known_destinations.csv')
colors=['#087969','#CD542D','#294A67','#858E94']
for l in ['en','zh']:
    cn=l=='zh'
    T=lambda a,b:b if cn else a
    plt.rcParams.update({'font.family':'Microsoft YaHei' if cn else 'Arial','font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,'xtick.color':'#324955','ytick.color':'#324955','text.color':'#163C48','axes.labelcolor':'#183744','axes.titlecolor':'#183744','axes.unicode_minus':False,'pdf.fonttype':42})
    def finish(fig,n):
        fig.savefig(p/f'{n}_{l}.pdf',bbox_inches='tight',pad_inches=.08)
        plt.close(fig)
    x=np.arange(1,51)*50
    fig,axes=plt.subplots(1,2,figsize=(7.6,2.13))
    for j,(ax,y) in enumerate(zip(axes,[100*arr('successes').sum(1)/arr('completed_episodes').sum(1),arr('post_update_mixed_kl').mean(1)])):
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.21)
        ax.tick_params(length=0,pad=4)
        ax.plot(x,y,color=colors[j],lw=2.1)
        ax.set_xticks([50,1000,2000,2500]);ax.set_xlim(0,2530)
        ax.set_xlabel(T('Training round','训练轮次'))
        if j==0:
            ax.set_title(T('Online success, all 20 goals','全部 20 个目标的在线成功率'),fontsize=11.5,loc='left')
            ax.set_ylim(0,104);ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        else:
            ax.set_title(T('Encoder KL per coordinate','编码器逐维平均 KL'),fontsize=11.5,loc='left')
            ax.axhline(.2,ls='--',lw=1.25,color=colors[2])
            ax.set_ylim(0,max(y)*1.07)
    fig.subplots_adjust(wspace=.31)
    finish(fig,'training')
    fig,ax=plt.subplots(figsize=(7.25,2.3))
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True);ax.grid(axis='x',alpha=.2)
    names=T(['Kitchen','Living room','Bedroom','Bathroom'],['厨房','客厅','卧室','浴室'])
    for y0,(sc,name) in enumerate(zip(['FloorPlan1','FloorPlan201','FloorPlan301','FloorPlan401'],names)):
        rr=[x for x in rows if x['scene']==sc]
        vals=[100*sum(int(x[k]) for x in rr)/(50*len(rr)) for k in ['correct','mean_correct']]
        ax.plot(vals,[3-y0]*2,color='#B9CDC9',lw=3,zorder=1)
        for j,d in enumerate(vals):
            ax.scatter([d],[3-y0],color=colors[1-j],s=52,zorder=3,label=T(['Sampled latents','Mean latents'][j],['双端采样','双端均值'][j]) if y0==0 else None)
            ax.annotate(f'{d:.1f}%',(d,3-y0),xytext=(8 if j==0 else -8,0),va='center',ha='left' if j==0 else 'right',color=colors[1-j],bbox=dict(facecolor='white',edgecolor='none',pad=.6),textcoords='offset points')
    ax.set_yticks([3,2,1,0],names);ax.set_xticks([0,25,50,75,100]);ax.set_xlim(-1.5,102);ax.set_ylim(-.4,3.4)
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,handletextpad=.3)
    finish(fig,'inference')
    # Destination table
    labels={(x['scene'],x['goal_node']):x for x in read(r/'videos/index.csv')}
    lines=[]
    for idx,rr in enumerate(rows):
        info=labels[rr['scene'],rr['goal']]
        name=info['label_zh' if cn else 'goal_label']
        if name=='放着笔记本电脑的床':name='床与笔记本电脑'
        if idx in [5,9,14]:lines.append(r'\addlinespace[3pt]')
        room=names[[0,5,9,14].index(idx)] if idx in [0,5,9,14] else ''
        fields=[room,name,rr['goal'],rr['arrivals'],rr['correct'],str(2*int(rr['correct']))+r'\%',rr['mean_correct']]
        lines.append(' & '.join(fields)+r'\\')
    (p/f'goalrows_{l}.tex').write_text('\n'.join(lines),encoding='utf8')
    if not (evaldir/'overlap_sensitivity.csv').exists():continue
    vals=read(evaldir/'overlap_sensitivity.csv')
    rowsfig=[q for q in vals if q['radius_m']=='1.0' and q['weight']=='room_equal']
    fig,ax=plt.subplots(figsize=(7.5,1.95))
    for i,key in enumerate(['all','possible','disjoint']):
        t=next(v for v in rowsfig if v['zone']==key)
        mean,lo,hi=[float(t[k]) for k in ['gap_pp','ci_low','ci_high']]
        ax.plot([lo,hi],[2-i]*2,color=colors[i],lw=2.8)
        ax.scatter([mean],[2-i],s=64,color=colors[i],zorder=3)
        ax.text(1.02,2-i,f'{mean:+.2f}   [{lo:+.2f}, {hi:+.2f}]',transform=ax.get_yaxis_transform(),va='center',fontsize=10.2)
    ax.set_yticks([2,1,0],T(['All goals','Possible overlap','Disjoint'],['全部目标','可能重叠','确定不重叠']))
    ax.set_ylim(-.48,2.48);ax.axvline(0,color='#718089',lw=1,ls='--');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
    ax.set_xlabel(T('Correct STOP gap (percentage points)','正确停车率差（百分点）'))
    ax.set_xlim(min(-.5,min(float(q['ci_low']) for q in rowsfig)-.2),max(float(q['ci_high']) for q in rowsfig)+.5)
    finish(fig,'gap')

