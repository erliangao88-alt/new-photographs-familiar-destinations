from native import *
import time
SAMPLES={
 'FloorPlan1':(4,'Stool|+00.70|+00.00|-00.51','Cabinet|-01.18|+00.50|-02.20'),
 'FloorPlan201':(0,'ArmChair|-04.38|+00.00|+06.02','TVStand|-02.39|+00.01|+06.30'),
 'FloorPlan301':(2,'Desk|+02.21|+00.01|-01.26','Chair|+02.43|+00.01|-00.99'),
 'FloorPlan401':(1,'SideTable|-03.17|+00.00|+00.17','Mirror|-03.45|+01.58|+01.52'),
}
MODES=('original','target','background')
def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def audit(c,p,tr,goal):
    q=lambda name,**kw:checked(c,name,renderImage=False,**kw).metadata['actionReturn']
    teleport(c,p[0],False)
    layout=fixed_status(c,'study').metadata['actionReturn']
    obj_sig,objects=object_poses(c.last_event)
    collider=q('GetStudyPhysicsSignature')
    reachable=sorted([tuple(round(v[i],3) for i in 'xyz') for v in q('GetReachablePositions')])
    assert np.allclose(reachable,sorted(p[::4,:3].round(3).tolist()),atol=.001)
    # Stratify by action, successful motion and contact. Use identical state-action probes.
    rng=np.random.default_rng(1959)
    checks=[]
    for a,name in enumerate(['MoveAhead','MoveBack','RotateLeft','RotateRight']):
        for blocked in ([False,True] if a<2 else [False]):
            pop=np.flatnonzero((tr[:,a]==np.arange(len(p)))==blocked)
            for i in sorted(rng.choice(pop,min(12,len(pop)),replace=False)):
                teleport(c,p[i],False)
                kw={'moveMagnitude':.25} if a<2 else {'degrees':90.}
                ev=c.step(action=name,renderImage=False,**kw)
                obs=np.array(pose(ev)); want=p[tr[i,a]]
                assert np.linalg.norm(obs[:3]-want[:3])<.002 and abs((obs[3]-want[3]+180)%360-180)<.03,(i,a,obs,want)
                checks.append([int(i),a,int(tr[i,a]),bool(ev.metadata['lastActionSuccess'])])
    paths=[]
    for i in np.linspace(0,len(p)//4-1,12,dtype=int)*4:
        ret=c.step(action='GetShortestPathToPoint',position=xyz(p[i]),target=xyz(p[goal]),allowedError=.51,renderImage=False)
        if ret.metadata['lastActionSuccess']:
            corners=[[round(float(cor[k]),4) for k in 'xyz'] for cor in ret.metadata['actionReturn']['corners']]
        else: corners=None
        paths.append([int(i),corners])
    assert sum(x[1] is not None for x in paths)>=6
    return dict(authored=layout,object_pose_sha256=obj_sig,object_count=len(objects),colliders=collider,
                reachable=reachable,transitions=checks,native_shortest_paths=paths,complete_transition_sha256=sha(tr))
def capture(scene):
    room,p24=load(scene)
    gi,target,bg=SAMPLES[scene]
    anchor=room['goal_pose_indices'][gi]
    assert anchor%6==0
    p=p24[::6].copy()
    with np.load(room['cardinal']) as v:
        tr=v['transitions']; assert np.allclose(v['poses'],p,atol=.001)
    goal=anchor//6
    baseline=None
    for cond in MODES:
        prefix=H/(scene+'.'+cond)
        report=Path(str(prefix)+'.json')
        if report.exists():
            prev=json.loads(report.read_bytes())
            if cond=='original': baseline=prev['geometry']
            continue
        c=make(scene)
        try:
            _=teleport(c,p[goal])
            original=c.last_event.frame.copy()
            slots=None
            if cond!='original':
                identity=target if cond=='target' else bg
                slots=checked(c,'SetStudyAlbedo',objectId=identity,r=.05,g=.65,b=.8).metadata['actionReturn']
            changed=teleport(c,p[goal]).frame.copy()
            mae=float(np.abs(original.astype(float)-changed).mean())
            print(scene,cond,'goal MAE',mae,'slots',slots,flush=True)
            if cond!='original': assert mae>.025,(scene,cond,mae)
            geom=audit(c,p,tr,goal)
            if cond=='original':baseline=geom
            else:
                for key in ['colliders','object_pose_sha256','reachable','native_shortest_paths','transitions','complete_transition_sha256']:
                    if baseline[key]!=geom[key]:
                        print('MISMATCH',key, str(baseline[key])[:300],str(geom[key])[:300],flush=True)
                        raise ValueError(key)
            rgbpath=Path(str(prefix)+'.rgb.npy')
            rgb=np.lib.format.open_memmap(rgbpath,mode='w+',dtype='uint8',shape=(len(p),224,224,3))
            for i,row in enumerate(p):
                rgb[i]=teleport(c,row).frame
                if i%250==0:print(scene,cond,i,'/',len(p),flush=True)
            rgb.flush()
            Image.fromarray(rgb[goal]).save(Path(str(prefix)+'.goal.png'))
            assert np.abs(rgb[goal].astype(float)-changed).mean()<.5
            report.write_text(json.dumps(dict(scene=scene,goal24=anchor,goal4=goal,index=gi,target=target,background=bg,geometry=geom,slots=slots,goal_mae=mae,states=len(p),rgb_sha256=sha(rgb)),indent=2))
            del rgb
        finally:c.stop()
if __name__=='__main__':
    for scene in sys.argv[1:]:capture(scene)
