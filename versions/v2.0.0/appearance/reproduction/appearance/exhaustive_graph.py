"""Exhaustive independent native checks of both translation actions at every cardinal pose.
Turns at 90 degrees are obtained by measuring each of the 4 absolute oriented views as well
as sampled native RotateLeft/Right actions in the pre-rollout audit.
"""
from capture import *
import collections
def all_pairs(tr):
    # Unweighted 0.25m movement, directions are headings; retain directed adjacency.
    n=len(tr)//4
    edges=[set(map(int,tr[i*4:i*4+4,:2].ravel()//4)) for i in range(n)]
    all_d=np.full((n,n),-1,np.int32)
    for i in range(n):
        q=collections.deque([i]);all_d[i,i]=0
        while q:
            k=q.popleft()
            for j in edges[k]:
                if all_d[i,j]<0:all_d[i,j]=all_d[i,k]+1;q.append(j)
    assert (all_d>=0).all()
    return all_d
def survey(scene):
    room,p24=load(scene);p=p24[::6]
    point_index={tuple(np.round(pos[[0,2]],3).tolist()):k//4 for k,pos in enumerate(p) if k%4==0}
    with np.load(room['cardinal']) as f:expected=f['transitions'].astype(np.int32)
    _,fg,bg=SAMPLES[scene]
    for cond in MODES:
        result=H/(scene+'.'+cond+'.exhaustive.json')
        if result.exists():continue
        c=make(scene)
        try:
            if cond!='original':checked(c,'SetStudyAlbedo',objectId=fg if cond=='target' else bg,r=.05,g=.65,b=.8)
            graph=np.full(expected.shape,-1,np.int32)
            for i,row in enumerate(p):
                for a,action in enumerate(('MoveAhead','MoveBack','RotateLeft','RotateRight')):
                    teleport(c,row,False)
                    args={'moveMagnitude':.25} if a<2 else {'degrees':90.}
                    ev=c.step(action=action,renderImage=False,**args)
                    o=np.array(pose(ev)); xy=tuple(np.round(o[[0,2]],3).tolist())
                    # Keys are 0.25m multiples in these four rooms.
                    ix=point_index.get(xy)
                    if ix is None:
                        ix=int(np.argmin(np.linalg.norm(p[::4][:,[0,2]]-o[[0,2]],axis=1)))
                    h=int(round(o[3]/90))%4
                    j=ix*4+h
                    assert np.linalg.norm(o[:3]-p[j,:3])<.002 and abs((o[3]-p[j,3]+180)%360-180)<.03
                    graph[i,a]=j
                if i%250==0:print(scene,cond,i,len(p),flush=True)
            assert np.array_equal(graph,expected)
            d=all_pairs(graph);assert np.array_equal(d,all_pairs(expected))
            result.write_text(json.dumps(dict(scene=scene,condition=cond,positions=len(d),directed_state_actions=graph.size,ordered_position_pairs=d.size,observed_transition_sha256=sha(graph),all_pair_distance_quarter_steps_sha256=sha(d),mismatched_edges=0,mismatched_distances=0),indent=2))
        finally:c.stop()
if __name__=='__main__':
    for scene in sys.argv[1:]:survey(scene)
