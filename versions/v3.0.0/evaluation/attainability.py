"""Reachability of training reference stop zones under the four-heading restriction."""
import numpy as np
from analyze import SCENES,readrows
from prepare import HERE,write,read,yaw

def main():
    byscene={};total={'episodes':0,'reach':0,'correct_stop':0}
    for sc in SCENES:
        geom=np.load(HERE/(sc+'.geometry.npz'))
        p=geom['poses'];d=geom['cardinal_cell_distances_m'];ids=np.arange(0,len(p),6)
        rows=list(readrows(HERE/(sc+'.cardinal.actor.jsonl.gz')))
        refs=geom['references'].tolist();targets={}
        for g in refs:
            zone=(d[ids//24,g//24]<=1)&(yaw(p[ids,3],p[g,3])<25)
            rr=[r for r in rows if r['experiment']=='known' and r['goal']==g]
            targets[str(g)]={'heading':float(p[g,3]),'eligible_graph_poses':int(zone.sum()),'episodes':len(rr),'reach':sum(r['reach_1m'] for r in rr),'correct_stop':sum(r['success'] for r in rr)}
            if zone.any():
                total['episodes']+=len(rr);total['reach']+=sum(r['reach_1m'] for r in rr);total['correct_stop']+=sum(r['success'] for r in rr)
        gallery=read(HERE/(sc+'.gallery.json'))
        unsolvable_novel=sum(not ((d[ids//24,g['goal']//24]<=1)&(yaw(p[ids,3],p[g['goal'],3])<25)).any()
            for g in gallery if g['group']!='known')
        assert unsolvable_novel==0
        byscene[sc]=dict(known_targets=targets,heldout_graph_goals_without_eligible_pose=unsolvable_novel)
    write(HERE/'cardinal_goal_attainability.json',dict(rooms=byscene,eligible_known_only=total))
if __name__=='__main__':main()
