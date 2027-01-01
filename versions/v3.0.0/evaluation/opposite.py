"""Retrospective geometry-only filter on the original paired starts."""
import collections
import numpy as np
from prepare import HERE,ROOT,read,write
from analyze import readrows,SCENES
def run():
    summary={}
    for pr in ['native','cardinal']:
        for method in ['actor','sf']:
            result=collections.Counter()
            for sc in SCENES:
                g=np.load(HERE/(sc+'.geometry.npz'))
                moves=g['cardinal_transitions'][:,:2].reshape(-1,4,2)//4
                d=g['native_anchor_distances_m']; graph=g['cardinal_cell_distances_m']
                pose=g['poses']
                file=HERE/(sc+'.'+pr+'.'+method+('.jsonl.gz' if pr=='cardinal' else '.jsonl'))
                for row in readrows(file):
                    if row['experiment']!='swap':continue
                    s=row['start']; target=row['goal'];other=row['cross_goal']
                    ca,cb=target//24,other//24
                    cell=s//24;result['all_arms']+=1
                    if s%6:continue
                    direction=(s%24)//6; first= moves[cell,direction]
                    if np.linalg.norm(pose[target,[0,2]]-pose[other,[0,2]])<=2.00001:continue
                    a,b=d[cell,ca],d[cell,cb]
                    if min(a,b)<1.25 or abs(a-b)>.500001:continue
                    best_a=graph[moves[cell,:,0],ca]<graph[cell,ca]
                    best_b=graph[moves[cell,:,0],cb]<graph[cell,cb]
                    if (best_a&best_b).any():continue
                    for action in [0,1]:
                        left,right=first[action],first[1-action]
                        if not (graph[left,ca]<graph[cell,ca] and graph[right,cb]<graph[cell,cb]):continue
                        if not (d[left,ca]+.02<a<d[right,ca]-.02 and d[right,cb]+.02<b<d[left,cb]-.02):continue
                        result['eligible_arms']+=1
                        result['correct_first_translation']+=row['actions'][0]==action
                        result['correct_stop']+=row['success'];result['cross_stop']+=row['cross_stop']
                        break
            summary[pr+'/'+method]=dict(result)
    write(HERE/'opposite_retrospective.json',summary)
if __name__=='__main__':run()
