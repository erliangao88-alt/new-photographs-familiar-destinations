"""Typeset measured tables and figures from the archived summaries (no model imports)."""
import argparse
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
SCENES=["FloorPlan1","FloorPlan201","FloorPlan301","FloorPlan401"]
ROOMS_ZH=["厨房","客厅","卧室","浴室"]
ROOMS_EN=["Kitchen","Living room","Bedroom","Bathroom"]
GOAL_NAMES={
"FloorPlan1": [(1740,"柜子","Cabinet"),(1218,"窗户正面","Front window"),(1122,"冰箱","Refrigerator"),(3324,"置物架","Shelving unit"),(2610,"凳子","Stool")],
"FloorPlan201": [(1944,"扶手椅","Armchair"),(2268,"餐桌","Dining table"),(3372,"深色沙发","Dark sofa"),(3576,"电视","Television")],
"FloorPlan301": [(1624,"放有电脑的床","Bed with laptop"),(1248,"白门","White door"),(1884,"书桌","Writing desk"),(396,"卧室窗户","Bedroom window"),(330,"高柜","Tall dresser")],
"FloorPlan401": [(2238,"浴缸与浴帘","Bathtub and curtain"),(786,"金属架","Metal rack"),(1673,"立柱洗手盆","Pedestal sink"),(3150,"马桶","Toilet"),(672,"白色壁架","White wall shelves")]}

def load(path):
    return json.loads(path.read_bytes())

def table(caption,header,body,align=None):
    align=align or "l"+"r"*(len(header)-1)
    lines=[r"\begin{center}\begin{minipage}{\linewidth}",r"{\small\bfseries "+caption+r"\par}\smallskip",
           r"\centering\small\begin{tabular}{@{}"+align+r"@{}}\toprule",
           " & ".join(header)+r"\\\midrule"]
    for cells in body:
        lines.append(" & ".join(map(str,cells))+r"\\")
    return "\n".join(lines+[r"\bottomrule\end{tabular}\end{minipage}\end{center}"])

def percent(a,b):
    return f"{100*a/b:.1f}"+r"\%" if b else "---"

def fig(file, caption, width=".94"):
    return "\n".join([r"\begin{center}\begin{minipage}{\linewidth}\centering",
        r"\includegraphics[width="+width+r"\linewidth]{"+file+r"}\par\smallskip",
        r"\raggedright\small "+caption,r"\end{minipage}\end{center}"])

def training(zh):
    win=load(BASE/'training_records/windows.json')
    z=zh
    rows=[]
    for k in ('first50','middle50','last50'):
        v=win[k]
        rows.append([f"{v['first']:,}--{v['last']:,}",f"{v['successes']:,}/{v['ended']:,}",percent(v['successes'],v['ended']),
                     f"{v['mean_reward']:+.3f}",f"{v['post_update_mixed_kl']:.3f}",str(v['gradient_clips'])])
    return table("表 1. 三个各含 409,600 环境步的在线训练窗口。" if z else
                 "Table 1. Three online training windows of 409,600 environment steps each.",
                 (["轮次","成功/结束","成功率","每步奖励","编码 KL","梯度裁剪次数"] if z else
                 ["Rounds","Success/ended","Success","Reward/step","Latent KL","Grad. clips"]),rows)+("\n\n每个窗口包含 3,200 次参数更新。在最后一个窗口，成功回合的平均起点距离为 1.948 米，平均实走距离 1.472 米、平均 15.20 步；机器人可以在距目标中心 1 米内停车。短程 SF 相对 RMS 训练误差为 32.69\\%，PPO 概率比超出裁剪区间的比例为 4.40\\%。全程裁剪 35/125,376 次。在线数据包括训练采样时的动作选择与自然结束回合；正式零样本测试则对固定权重抽取起点，分别对状态与目标采样。两组数据的分母和动作分布都应独立报告。"
                 if z else "\n\nEach window contains 3,200 optimizer steps. In the last window, successful episodes started 1.948\\,m from the goal on average, travelled 1.472\\,m and lasted 15.20 actions. The 1\\,m acceptance radius allows a successful stop before the goal centre. Short-horizon training SF relative RMS error averaged 32.69\\%; 4.40\\% of PPO action ratios fell outside the clip interval. Gradients were clipped on 35 of 125,376 updates over the entire run. The online denominator counts naturally ended training episodes under the collection policy. Frozen evaluation draws starts under a separate protocol and samples both state and goal latents.")

def controls(z):
    s={r['slice']:r for r in load(BASE/'evaluation/native.actor.summary.json')['summaries']}
    rows=[]
    for i,scene in enumerate(SCENES):
        for j,(node,cn,en) in enumerate(GOAL_NAMES[scene]):
            r=s[f"{scene}/known/{node}"]; n=r['n']
            assert n==50
            rows.append([(ROOMS_ZH if z else ROOMS_EN)[i] if j==0 else "",cn if z else en,str(node),
                         f"{r['reach_1m']}/{n}",f"{r['success_1m']}/{n}",percent(r['success_1m'],n)])
    r=s['all/known']; assert r['n']==950
    rows.append([r"\textbf{"+("合计" if z else "Total")+"}","","",f"{r['reach_1m']}/950",f"{r['success_1m']}/950",percent(r['success_1m'],950)])
    return table("表 2. 冻结 Actor 的已知目标对照。每行采用 50 个随机合法起点，原生 15 度转向。" if z else
      "Table 2. Frozen Actor on known destinations. Each row uses 50 random feasible starts and native 15-degree turns.",
      ["房间","目标","参考视图","到达","正确停车","正确停车率"] if z else ["Room","Destination","View ID","Arrival","Correct STOP","Correct-stop rate"],rows,"llrrrr")

if __name__=="__main__":
    for lang in ['zh','en']:
        z=lang=='zh'
        for name,fn in [('training',training),('controls',controls)]:
            (HERE/f'{name}_{lang}.tex').write_text(fn(z),encoding='utf8')
