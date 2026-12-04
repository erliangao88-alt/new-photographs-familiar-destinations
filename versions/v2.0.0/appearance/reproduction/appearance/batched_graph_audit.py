"""Exhaustively call native LoCoBot transport primitives in fixed-layout batches."""
from exhaustive_graph import *
from native import create_controller
def run(scene):
    rec,p24=load(scene);p=p24[::6]
    _,fg,bg=SAMPLES[scene]
    with np.load(rec['cardinal']) as v: expected=v['transitions'].astype(np.int32)
    anchors=p[::4,:3]
    ref_data={}
    for cond in MODES:
        dest=H/(scene+'.'+cond+'.audit.json')
        if dest.exists():continue
        c=create_controller(H/'audit_player/AI2THOR.exe',fixed_layout=True,scene=scene,width=224,height=224,gridSize=.25,rotateStepDegrees=90,fieldOfView=90,renderDepthImage=False,renderInstanceSegmentation=False,agentMode='locobot',applyActionNoise=False,snapToGrid=False)
        try:
            if cond!='original':checked(c,'SetStudyAlbedo',objectId=fg if cond=='target' else bg,r=.05,g=.65,b=.8)
            record=json.loads((H/(scene+'.'+cond+'.json')).read_bytes())
            gb=teleport(c,p[record['goal4']]).frame
            rgb_old=np.asarray(Image.open(H/(scene+'.'+cond+'.goal.png')))
            assert np.abs(gb.astype(float)-rgb_old).mean()<.01
            teleport(c,p[0],False)
            sig=checked(c,'GetStudyPhysicsSignature',renderImage=False).metadata['actionReturn']; assert sig==record['geometry']['colliders']
            output=[]
            for start in range(0,len(anchors),16):
                coords=[xyz(row) for row in anchors[start:start+16]]
                ret=checked(c,'StudyCardinalSweep',centers=coords,renderImage=False).metadata['actionReturn']
                output.append(np.array(ret).reshape(-1,4))
            actual=np.concatenate(output);graph=np.empty(len(actual),np.int32)
            for i,row in enumerate(actual):
                j=int(np.argmin(np.linalg.norm(anchors-row[:3],axis=1)))
                assert np.linalg.norm(anchors[j]-row[:3])<.002
                yaw_bin=round(row[3]/90)%4
                assert abs((row[3]-yaw_bin*90+180)%360-180)<.02
                graph[i]=4*j+yaw_bin
            graph=graph.reshape(expected.shape)
            assert np.array_equal(graph,expected),(scene,cond,np.argwhere(graph!=expected)[:10])
            ds=all_pairs(graph)
            assert np.array_equal(ds,all_pairs(expected))
            oldfile=H/(scene+'.'+cond+'.exhaustive.json')
            if oldfile.exists():assert json.loads(oldfile.read_bytes())['observed_transition_sha256']==sha(graph)
            dest.write_text(json.dumps(dict(scene=scene,condition=cond,positions=len(anchors),directed_state_actions=graph.size,ordered_position_pairs=ds.size,observed_transition_sha256=sha(graph),all_pair_distance_quarter_steps_sha256=sha(ds),mismatched_edges=0,mismatched_distances=0,colliders=sig,maximum_translation_tolerance_m=.002),indent=2))
            print(scene,cond,graph.size,ds.size,'passed',flush=True)
        finally:c.stop()
if __name__=='__main__':
    for scene in sys.argv[1:]:run(scene)
