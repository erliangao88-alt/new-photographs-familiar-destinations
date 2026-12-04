"""Qualify training anchors and native capsule survey starts using the fixed training map."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import shapely

HERE=Path(__file__).resolve().parent
PROJECT=Path(os.environ["VUSFA_ROOT"])
ASSETS=PROJECT/'experiments/four_room/assets'
sys.path.insert(0,str(PROJECT))
from vusfa.env.fine_distance_field import CollisionField

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    cat=json.loads((ASSETS/'catalog.json').read_bytes()); output={}; details={}
    for r,scene in enumerate(cat['room_order']):
        rec=cat['rooms'][scene]; folder=Path(rec['anchors']); pp=folder/(scene+'.poses.npy'); dp=ASSETS/(scene+'.distances.npy'); assert sha(pp)==rec['pose_sha256'] and sha(dp)==rec['distance_sha256']
        poses=np.load(pp,allow_pickle=False); table=np.load(dp,allow_pickle=False)
        loc=poses[::24, [0,2]].astype(np.float64)
        for g,(aid,name) in enumerate(zip(rec['goal_pose_indices'],rec['labels'])):
            gid=5*r+g; goal=poses[aid,[0,2]].astype(np.float64); diff=goal-loc
            eu=np.linalg.norm(diff,axis=1); geo=table[:,g]
            frontier=(eu>3.00001)&(geo>3.00001); alternative=geo>3.00001
            yaw=np.round(np.rad2deg(np.arctan2(diff[:,0],diff[:,1]))/15).astype(int)%24
            starts=[]
            for base in np.flatnonzero(alternative):
                starts.append(dict(base_position=int(base),xyz=poses[base*24,:3].tolist(),euclidean_m=float(eu[base]),geodesic_m=float(geo[base]),meets_both=bool(frontier[base]),facing_anchor_id=int(base*24+yaw[base]),all_heading_ids_inclusive=[int(base*24),int(base*24+23)]))
            starts.sort(key=lambda s:(not s['meets_both'], abs(s['geodesic_m']-3.5),s['base_position']))
            output[gid]=dict(scene=scene,goal_local=g,anchor=aid,label=name,goal_pose=poses[aid].tolist(),valid_position_count_both=int(frontier.sum()),valid_count_geodesic=int(alternative.sum()),maximum_geodesic_m=float(geo.max()),maximum_euclidean_m=float(eu.max()),choices=starts)
    (HERE/'start_candidates.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print('Wrote start_candidates.json',flush=True)
    for gid in (11,12,17):
        item=output[gid]; scene=item['scene']; rec=cat['rooms'][scene]; src=Path(rec['anchors']); sp=src/(scene+'.survey.npz'); fp=src/(scene+'.field.npz')
        with np.load(fp) as data:
            assert sha(fp)==rec['field_sha256'] and sha(sp)==str(data['survey_sha256'])
            field=CollisionField(shapely.from_wkb(data['boundary'].tobytes()),data['vertices'],data['graph'],data['origin'],float(data['spacing']))
        with np.load(sp) as data:
            ids=data['indices']; spacing=float(data['spacing']); origin=data['origin'].astype(np.float64)
        pos=np.zeros((len(ids),4)); pos[:,[0,2]]=origin[[0,2]]+ids*spacing; pos[:,1]=origin[1]
        goal=np.array(item['goal_pose']); eu=np.linalg.norm(pos[:,[0,2]]-goal[[0,2]],axis=1)
        geo=field.many(pos,np.broadcast_to(goal,pos.shape)).astype(np.float64)
        order=np.argsort(geo)[::-1]; both=(geo>3.00001)&(eu>3.00001); valid=geo>3.00001
        # The survey map for these two rooms is a union of 0.025m squares,
        # without barrier subtraction or local boundary replacement. Every point
        # in a square can join its surveyed center inside it within h/sqrt(2).
        with np.load(fp) as data:
            assert str(data['barriers_sha256'])=='' and not (src/(scene+'.boundary.npz')).exists()
        details[gid]=dict(scene=scene,survey_centers=len(pos),field_half_diagonal_m=spacing/math.sqrt(2),max_geo_on_centers_m=float(geo.max()),continuous_polygon_geodesic_upper_bound_m=float(geo.max()+spacing/math.sqrt(2)),max_eu_on_centers_m=float(eu.max()),centers_both_gt3=int(both.sum()),centers_geo_gt3=int(valid.sum()),candidates=[dict(xyz=pos[i,:3].tolist(),euclidean_m=float(eu[i]),geodesic_m=float(geo[i]),survey_index=ids[i].tolist()) for i in order[:32]])
        if gid == 17:
            probes = []
            for x, z in ((.360,3.560),(.361,3.561),(.362,3.562),(.3625,3.5625)):
                p=np.array([[x,origin[1],z,0.]])
                assert field.poly.covers(shapely.Point((p[0,[0,2]]-field.origin)/spacing))
                probes.append(dict(xyz=p[0,:3].tolist(),
                                   geodesic_m=float(field.many(p,goal[None,:])[0]),
                                   euclidean_m=float(np.linalg.norm(p[0,[0,2]]-goal[[0,2]]))))
            details[gid]['continuous_boundary_probes_not_surveyed']=probes
        print(gid,{k:v for k,v in details[gid].items() if k!='candidates'},details[gid]['candidates'][0],flush=True)
        (HERE/'fine_grid_exceptions.json').write_text(json.dumps(details,indent=2),encoding='utf-8')

if __name__=='__main__': main()

