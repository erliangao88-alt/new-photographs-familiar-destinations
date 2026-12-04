from pathlib import Path
from build_tables import BASE,HERE,table,fig,load,SCENES,ROOMS_ZH,ROOMS_EN
from build_results import readcsv
import shutil

for z,l in [(True,'zh'),(False,'en')]:
    def T(a,b):return a if z else b
    u=readcsv(BASE/'unseen/checks/room_counts.csv')
    counts=[r for r in u if r['arm']=='random' and float(r['radius_m'])==1.]
    rows=[]
    for room in [2,3,202,203,302,303,402,403]:
        rr=[r for r in counts if r['scene']==f'FloorPlan{room}']
        def cell(group):
            q=next(r for r in rr if r['group']==group)
            return f"{q['correct_stop']}/{q['episodes']}" if int(q['episodes']) else T('无此组','No stratum')
        rows.append([f"FloorPlan{room}",cell('high'),cell('low'),str(sum(int(r['reach']) for r in rr)),str(sum(int(r['episodes']) for r in rr))])
    (HERE/f'unseen_table_{l}.tex').write_text(table(T('表 6. 新布局原生零样本评测。高、低分别为正确停车次数/该组回合数。','Table 6. Native zero-shot evaluation in unseen rooms. High and low cells show correct stops/trials.'),
         T(['新房间','高相似图','低相似图','到达','总回合'],['New scene','High similarity','Low similarity','Arrivals','All trials']),rows),encoding='utf8')
    (HERE/f'appearance_fig_{l}.tex').write_text(fig('goal_photos.png',T('图 4. 四个房间的实拍目标图。各行从左至右为原图、目标家具改色、背景家具改色；旧照片条件复用第一列。','Figure 4. Native goal photographs. Each row shows the original image, the target recolour and the background recolour. The stale-photo arm uses the left column.'),'.60'),encoding='utf8')
    g=readcsv(BASE/'appearance/tables/outcomes.csv')
    cond=['original','target','background','stale']
    rows=[]
    for i,room in enumerate(SCENES):
        vals=[next(r for r in g if r['protocol']=='native' and r['scene']==room and r['condition']==c) for c in cond]
        rows.append([(ROOMS_ZH if z else ROOMS_EN)[i]]+[f"{r['correct_stop']}/{r['n']}" for r in vals])
    rows.append([T('合计','Total'),'128/200','47/200','115/200','127/200'])
    (HERE/f'appearance_table_{l}.tex').write_text(table(T('表 7. 布局固定时，每个房间四种外观条件下的原生正确停车次数。','Table 7. Native correct stops under the four appearance conditions in each room.'),
        T(['房间','原图原景','目标换色/新照','背景换色/新照','目标换色/旧照'],['Room','Original','Target/fresh','Background/fresh','Target/stale']),rows),encoding='utf8')
shutil.copyfile(BASE/'appearance/goal_photos.png',HERE/'goal_photos.png')
shutil.copyfile(BASE/'unseen/target_examples.jpg',HERE/'target_examples.jpg')
