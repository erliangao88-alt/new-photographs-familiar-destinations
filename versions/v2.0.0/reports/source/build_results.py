"""Render matched Chinese/English report from committed experiment summaries."""
import argparse
import csv
from pathlib import Path
import shutil
from build_tables import BASE, HERE, SCENES, ROOMS_EN, ROOMS_ZH, fig, load, percent, table

def n(v):return f"{v:,}"
def ratio(a,b):return f"{n(a)}/{n(b)}"
def interval(d):
    l,h=d["ci95_pp"]
    return f"{d['estimate_pp']:+.2f} [{l:+.2f}, {h:+.2f}]"
def sect(s):return r"\section{"+s+"}"
def sub(s):return r"\subsection{"+s+"}"
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))

def build(z, dat, sf_file):
    def T(a,b):return a if z else b
    E=BASE/'evaluation';A=BASE/'appearance';U=BASE/'unseen/checks'
    d=load(dat)
    su=d['summaries']; x=su['all/all/all']
    effects=d['room_equal_population_weighted_high_minus_low']
    a,b=[effects['success_1m/'+k] for k in ['all','disjoint']]
    passed=d['pass_through']['all/all/all']['passed']
    card=load(E/'cardinal.actor.summary.json')
    natbase=load(E/'native.actor.summary.json'); audit=load(E/'native.actor.audit.json')
    sf=load(sf_file)
    sr={r['slice']:r for r in sf['summaries']}
    r_known=next(r for r in natbase['summaries'] if r['slice']=='all/known')
    assert r_known['n']==950 and r_known['success_1m']==574
    g=readcsv(A/'tables/outcomes.csv')
    alpha={r['condition']:r for r in g if r['protocol']=='native' and r['scene']=='all'}
    assert [int(alpha[j]['correct_stop']) for j in ('original','target','background','stale')]==[128,47,115,127]
    unseen=readcsv(U/'pooled_totals.csv')
    new={r['group']:r for r in unseen if r['arm']=='random'}
    assert [int(new[k]['correct_stop']) for k in ['all','low','high']]==[27,20,7]
    RZ=ROOMS_ZH if z else ROOMS_EN
    if z:
        abstract=(f"一张留出目标图所指的地方，可能与旧终点共享同一个有效停车位。我们用一套冻结的后继表征导航策略，在四间熟悉房间、八间同类型新房间以及保持布局的家具换色条件下检验这种邻近效应。四间熟悉房间的原生仿真共检验 {n(d['goals'])} 张新目标图、{n(x['n'])} 个回合：{n(x['reach_1m'])} 次到达，{n(x['success_1m'])} 次正确主动停车，后者中 {n(x['correct_also_old'])} 次也能给旧终点得分。高相似度的正确停车优势为 {a['estimate_pp']:.2f} 个百分点，在停车区明确分离后为 {b['estimate_pp']:.2f} 个百分点。固定房间、家具颜色与起点，仅改变给机器人的目标照片，熟悉旧照与现场新照的正确停车数分别为 127/200 和 47/200。换图能够改变路线，但其效果不能简化为机械地去找视觉上最近的旧目标。由此，我们主张分别报告到达、停车以及旧终点归属，并提出可检验的地标枢纽猜想。")
    else:
        abstract=(f"A held-out goal photograph can admit a parking pose that also earns credit for a training goal. We test this possibility in a frozen successor-feature navigator across four familiar rooms, eight unseen layouts and a geometry-preserving material intervention. In native simulation, {n(d['goals'])} held-out targets in familiar rooms yielded {n(x['reach_1m'])} arrivals and {n(x['success_1m'])} correct active stops in {n(x['n'])} episodes. Of those stops, {n(x['correct_also_old'])} also satisfied a training goal. The correct-stop advantage of visually similar targets was {a['estimate_pp']:.2f} percentage points overall and {b['estimate_pp']:.2f} points for disjoint success regions. In a fixed recoloured world, changing only the photograph from a familiar old view to a current view reduced correct stopping from 127/200 to 47/200. Image swaps changed routes, although their effects did not reduce to selection of the visually nearest training endpoint. We propose reporting arrival, active stopping and the assignment of the final pose to old goals, and derive a testable landmark-hub conjecture.")
    lang='zh' if z else 'en'
    abstract=abstract.replace('高相似度的正确停车优势为', '四房间等权计算，高相似度的正确停车优势为').replace('The correct-stop advantage', 'Averaging rooms equally, the correct-stop advantage')
    (HERE/f'abstract_{lang}.tex').write_text(abstract,encoding='utf8')
    blocks=[]
    blocks += [sect(T("熟悉房间中的新目标","New goals in familiar rooms"))]
    blocks += [T("四间房间的余弦分组阈值依次为 0.764、0.772、0.798、0.782。分离组采用保守的几何判据：对本房间每一个参照终点，若新旧中心的可行走距离超过两倍评分半径，或朝向差超过两倍角度容差，便不可能有一个位姿同时合格。其余标为可能重叠；实际的双重得分另在最终位姿与该房间的参照终点核对。主分析按原生 15 度转向、任意合法朝向下的前后移动执行。另以测得的四朝向转移表完成普查，用于检验改变动作离散化后结论是否保留。两种动作集的成功率分别计算。",
    "Room-specific cosine cutoffs were 0.764, 0.772, 0.798 and 0.782, in kitchen-to-bathroom order. We certify disjointness when every scored training-reference centre lies more than twice the walking radius away or differs in heading by more than twice the angular tolerance. Remaining cases are labelled potentially overlapping; actual dual credit is evaluated at the final pose with respect to the same reference panel. Native trajectories use 15-degree turns and allow forward or backward motion at noncardinal headings. An additional census uses measured four-heading transitions. Its 90-degree turns change the action set, so protocol-specific success rates are reported separately.")]
    rows=[]
    for i,sc in enumerate(SCENES):
        v=su[sc+'/all/all']; hi=su[sc+'/high/all'];lo=su[sc+'/low/all']
        dihi=su[sc+'/high/disjoint']; dilo=su[sc+'/low/disjoint']
        rows.append([RZ[i],n(v['n']),n(v['reach_1m']),n(v['success_1m']),n(v['correct_also_old']),
                     percent(hi['success_1m'],hi['n'])+' / '+percent(lo['success_1m'],lo['n']),
                     percent(dihi['success_1m'],dihi['n'])+' / '+percent(dilo['success_1m'],dilo['n'])])
    blocks += [table(T("表 3. 熟悉房间留出目标的原生评测。高/低为各组正确停车率。","Table 3. Native held-out results. High/low entries are correct-stop rates within each stratum."),
         T(["房间","回合","到达","停车","双重得分","全部 高/低","分离 高/低"],["Room","Trials","Arrival","STOP","Dual","All high/low","Disjoint high/low"]),rows)]
    rows=[]
    for domain in ['all','possible','disjoint']:
        cs=[su['all/'+g+'/'+domain] for g in ['high','low']]
        rows.append([{'all':T('全部','All'),'possible':T('可能重叠','Possible overlap'),'disjoint':T('分离','Disjoint')}[domain],
            *[ratio(v['success_1m'],v['n']) for v in cs],interval(effects['success_1m/'+domain])])
    blocks += [table(T("表 4. 视觉相似度与主动停车。各房间的高、低相似组分别按该组在目标库中的重叠构成加权，最后对房间差值等权平均；括号内为目标聚类 95\\% 区间。","Table 4. Appearance and active stopping. Contrasts are high minus low in percentage points, weighted by each similarity group’s own gallery overlap composition within room, then averaged equally over rooms; brackets give goal-cluster 95\\% intervals."),
        T(["停车区","高相似停车/回合","低相似停车/回合","差值 [95\\% 区间]"],["Zones","High stops/trials","Low stops/trials","Difference [95\\% interval]"]),rows)]
    blocks += [T(f"将同一批轨迹按 1.0、0.5、0.25 米重算，正确停车依次为 {n(x['success_1m'])}、{n(x['success_0p5m'])}、{n(x['success_0p25m'])} 次；分母同为 {n(x['n'])}。在四朝向普查中，2,690 张图对应 26,900 个回合，2,444 次到达、1,443 次正确停车、924 次双重得分。房间等权的相似度差从全体的 +6.11 个百分点降至分离组的 +0.38。这个几何上的衰减也出现在先前的单厨房实验中。",
    f"Rescoring the same {n(x['n'])} native trajectories at 1.0, 0.5 and 0.25\\,m yields {n(x['success_1m'])}, {n(x['success_0p5m'])} and {n(x['success_0p25m'])} correct stops. In the four-heading census, 2,690 images produced 2,444 arrivals, 1,443 correct stops and 924 dual-credit stops in 26,900 episodes. The room-equal similarity advantage fell from +6.11 points to +0.38 for disjoint goals. The earlier single-kitchen experiment showed the same attenuation.")]
    blocks.append(fig('proximity_'+lang+'.pdf',T("图 2. 评分区域分离前后，视觉相似度优势的变化。四房间线段为 95\\% 目标聚类区间。早期单厨房标出公开的点估计。","Figure 2. Similarity contrasts before and after isolating spatially distinct destinations. Segments are four-room 95\\% goal-cluster intervals. The earlier kitchen study is shown as published point estimates.")))
    blocks += [sub(T("走过目标以后，机器人在哪里交卷","Where does the agent stop after passing the goal?"))]
    alternative=d['disjoint_nearest_minus_matched']; restricted=d['disjoint_nearest_minus_matched_within_half_m']
    pa=d['pass_through']; rows=[]
    for k,title in [('passed',T('已到达、未正确停','Reached, no correct stop')),('never',T('从未到达','Never reached'))]:
        rr=pa['all/all/all'][k]
        rows.append([title,n(rr['n']),n(rr['old_stop']),percent(rr['old_stop'],rr['n']),n(rr['outside']),n(rr['timeout']),n(rr['nearest_old'])])
    blocks.append(table(T("表 5. 熟悉房间中未正确停车的原生回合。最后一列是旧终点停车的子集。","Table 5. Native episodes without a correct stop. The last column is a subset of old-goal stops."),
      T(["轨迹","回合","旧终点","占该行","其他地点","超时","最像旧图"],["Trajectory","Episodes","Old STOP","Row share","Other STOP","Timeout","Nearest old"]),rows))
    blocks.append(T(f"在已到达却未正确停车的 {n(passed['n'])} 个回合中，{n(passed['old_stop'])} 次停在旧终点，{n(passed['nearest_old'])} 次停在视觉上最相似的旧目标。对停车区分离的任务，从同一回合其他旧终点中挑出与视觉最近者起点距离最接近的一个作参照。视觉最近旧目标减去距离匹配参照的错停差为 {interval(alternative)} 个百分点；把两个旧终点从起点出发的距离差限制在 0.5 米内，结果为 {interval(restricted)}。这个比较控制了可达性的一项因素，目标本身的停车倾向仍需换图实验检验。",
    f"Among {n(passed['n'])} visits without correct stopping, {n(passed['old_stop'])} ended at a training goal and {n(passed['nearest_old'])} at the visually nearest one. On disjoint tasks, we compare the visually nearest old goal with a different old goal matched as closely as possible on distance from that episode's start. The difference in erroneous stopping was {interval(alternative)} points; limiting the matched distance discrepancy to 0.5\\,m yielded {interval(restricted)}. Matching controls one component of accessibility. A paired change of photograph tests whether the association follows the requested image."))
    never=pa['all/all/all']['never']
    share_pass=100*passed['old_stop']/passed['n']
    share_never=100*never['old_stop']/never['n']
    blocks.append(T(f"把分母限定为到过新目标但未正确停下的回合，有 {share_pass:.1f}\\% 把最终停车位留在了某个训练终点。另一个参照是从未到达所给新目标的失败回合，其中 {share_never:.1f}\\% 也停在旧终点。这两类轨迹都能揭示旧地点在行为中的分量，但两组形成于导航之后，差值不宜解释为路过本身造成的效应。",f"Among agents that visited the novel destination without stopping correctly, {share_pass:.1f}\\% eventually parked at an old destination. The corresponding share among failures that never reached the requested goal was {share_never:.1f}\\%. These conditional rates locate the final decisions in both kinds of failure. They describe trajectories selected by their outcomes and cannot attribute a causal effect to passing through."))
    if dat.name=='native.actor.census.json':
        breakdown=load(HERE/'pass_final_pose.json')
        near=sum(v for k,v in breakdown.items() if k.startswith('heading_only:'))
        far=sum(v for k,v in breakdown.items() if k.startswith('outside_radius:'))
        timed=sum(v for k,v in breakdown.items() if k.startswith('timeout:'))
        assert near+far+timed==passed['n']
        blocks.append(T(f"这些路过回合还有两种不同的结局。{n(near)} 次主动停车时仍在新目标 1 米内，但最终朝向不合格；{n(far)} 次停车时已离开其 1 米范围。另有 {n(timed)} 次耗尽步数。图 3 给出第一种情况的真实轨迹。",f"Of these pass-throughs, {n(near)} ended in an active stop still within 1 m of the assigned centre, with the wrong heading. Another {n(far)} ended in a stop outside the metre radius and {n(timed)} exhausted the action budget. Figure 3 gives a recorded instance of the first outcome."))
    blocks.append(fig('route_'+lang+'.pdf',T("图 3. 浴室留出目标 276 的第 6 个起点（试次从 0 编号）。机器人第 25 步进入新目标成功区，第 43 步停在距新目标 0.284 米处，朝向误差却为 75 度；终态满足训练目标 786。左图箭头标出朝向，右图两条虚线分属各自纵轴。此例按真实记录选作展示，分布见表 5。","Figure 3. Bathroom view 276, trial 5 (zero-based). The agent entered the assigned region at step 25. At step 43 it stopped 0.284 m from the new centre but faced 75° away from its required heading. This pose satisfied old goal 786. Arrows show headings; the dotted lines use their corresponding vertical axes. Table 5 gives population counts.")))
    blocks.append(sub(T("同起点换图与后继价值选动作","Paired image swaps and successor-value action selection")))
    ss=audit['swaps']['all'];pair=natbase['paired'];nn=sr['all/heldout'];sw=sr['all/swap']
    blocks.append(T(f"换图组包含 160 对回合。对于同一目标对的两个请求，原生随机器人的起点、朝向以及三条随机数流完全匹配。换图改变了 {ss['changed_endpoint']//2}/160 对的终态；但在 320 个请求中，只有 5 次停在所给目标、4 次停在配对另一目标、103 次停到其他旧终点、208 次停在其他位置。对每张图预先指定视觉最近的旧终点后，15/320 次停在当前请求的视觉最近者，31/320 次停在另一请求的视觉最近者。成对的房间等权差为 {interval(ss['instructed_visual_nearest_minus_alternate_visual_nearest_pp'])} 个百分点。这个方向与“换哪张图就去哪个视觉最近的旧目标”不符。熟悉终点获得的信用和旧终点吸引是可测的；把策略归为逐图最近邻检索缺少行为依据。",
    f"The two arms of each of 160 pairs share the start, heading and all three random streams. Changing the request changed the terminal pose in {ss['changed_endpoint']//2}/160 pairs. Across 320 arms, five stops satisfied the requested goal, four the alternative, 103 another trained destination and 208 another location. Fifteen stops satisfied the old goal most similar to the instructed image, versus 31 for the old goal most similar to the alternative image. The matched room-equal difference was {interval(ss['instructed_visual_nearest_minus_alternate_visual_nearest_pp'])} points. This runs against a universal nearest-image retrieval account. Familiar locations earn measurable credit, yet their attraction does not mean each new request sends the agent to its closest training photograph."))
    blocks.append(T("高、低相似组各有 160 个换图请求。高相似组在指令目标和配对目标分别停了 2 次和 1 次，低相似组分别为 3 次和 3 次。指令目标的正确停止数接近地板，解释目标选择性时需要同时考察换图是否改变路径以及最后停在何处。", "Each similarity stratum contributed 160 swap requests. At high similarity, two stops satisfied the instruction and one the alternative. At low similarity the corresponding counts were three and three. Correct stops sit near a floor in both strata, making changes of route and the destinations of erroneous stops especially informative."))
    blocks.append(T(f"我们还沿用原 Actor 的停车门控。当 Actor 决定继续移动时，在仿真中分别预演合法动作，按下一画面的估值 $\\psi^\\top\\omega$ 选取移动方向。此规则借用模拟器查询，评测意义是检验动作选择规则的稳健性。使用匹配的原生起点与图像，其留出回合中到达 {nn['reach_1m']}/{nn['n']}、正确停 {nn['success_1m']}/{nn['n']}、超时 {nn['timeout']}/{nn['n']}；换图组分别为 {sw['reach_1m']}/{sw['n']}、{sw['success_1m']}/{sw['n']}、{sw['timeout']}/{sw['n']}。两种控制器共享 STOP 门控，价值前瞻也不等于从一张观测直接预测四个动作价值。\\cite{{barreto}}",
    f"The successor-value rule uses the Actor's STOP proposal. When movement is proposed, it previews legal actions in the simulator and selects the successor observation with greatest estimated $\\psi^\\top\\omega$. This is a decision-rule robustness check using simulator access. On matched native held-out trials it recorded {nn['reach_1m']}/{nn['n']} arrivals, {nn['success_1m']}/{nn['n']} correct stops and {nn['timeout']}/{nn['n']} timeouts; on swap arms the counts were {sw['reach_1m']}/{sw['n']}, {sw['success_1m']}/{sw['n']} and {sw['timeout']}/{sw['n']}. Both controllers share the STOP gate. The lookahead evaluates simulated consequences rather than directly reading four action values from the current observation.\\cite{{barreto}}"))
    if dat.name=='native.actor.census.json':
        blocks.append(T('同样的 320 个留出任务由原 Actor 执行时，到达 21 次、正确停 14 次；在同样的 320 个换图任务上到达 8 次、正确停 5 次。冻结同一估值网络，改变根据估值选动作的规则，并未提高这些任务的正确停车数。', 'On the identical 320 held-out tasks, the original Actor arrived 21 times and stopped correctly 14 times; on the identical 320 swap arms, it arrived eight times and stopped correctly five times. Changing action selection with the same frozen value model yielded fewer correct stops in both matched comparisons.'))
    (HERE/f'familiar_{lang}.tex').write_text('\n\n'.join(blocks),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--typeset-fixture',action='store_true');a=p.parse_args()
    d=BASE/'evaluation'/('native.actor.tier32.json' if a.typeset_fixture else 'native.actor.census.json')
    sf=BASE/'evaluation'/('native.sf.summary.json' if a.typeset_fixture else 'native.sf.paired640.summary.json')
    for z in [True,False]:build(z,d,sf)
