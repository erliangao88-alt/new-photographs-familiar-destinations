"""Audit standard and fine-survey start distances in the two compact rooms."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path
import numpy as np
import shapely

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['VUSFA_ROOT'])
sys.path.insert(0,str(ROOT))
from vusfa.env.fine_distance_field import CollisionField


def main():
    assets=ROOT/'experiments/four_room_single/assets'
    cat=json.loads((assets/'catalog.json').read_bytes())
    report={}
    for gid in [11,12,17,18]:
        scene=cat['room_order'][gid//5]
        rec=cat['rooms'][scene]
        goal=np.asarray(rec['targets'][gid%5]['pose'])
        folder=Path(rec['anchors'])
        field_file=folder/(scene+'.field.npz')
        survey_file=folder/(scene+'.survey.npz')
        with np.load(field_file) as d:
            assert hashlib.sha256(field_file.read_bytes()).hexdigest()==rec['field_sha256']
            assert hashlib.sha256(survey_file.read_bytes()).hexdigest()==str(d['survey_sha256'])
            assert not str(d['barriers_sha256']) and not (folder/(scene+'.boundary.npz')).exists()
            field=CollisionField(shapely.from_wkb(d['boundary'].tobytes()),d['vertices'],d['graph'],d['origin'],float(d['spacing']))
        with np.load(survey_file) as d:
            ids=d['indices'];h=float(d['spacing']);origin=d['origin'].astype(float)
        p=np.zeros((len(ids),4))
        p[:,[0,2]]=origin[[0,2]]+ids*h
        p[:,1]=origin[1]
        geodesic=field.many(p,np.broadcast_to(goal,p.shape)).astype(float)
        geo=np.load(assets/(scene+'.distances.npy'))[:,gid%5]
        direct=np.linalg.norm(p[:,[0,2]]-goal[[0,2]],axis=1)
        # A covering square around each 25 mm survey centre contributes at most h/sqrt(2).
        report[gid]=dict(scene=scene,goal_node=rec['goal_pose_indices'][gid%5],standard_starts=len(geo),
            maximum_standard_m=float(geo.max()),survey_centers=len(p),spacing_m=h,
            max_fine_m=float(geodesic.max()),centers_gt3=int((geodesic>3.).sum()),
            polygon_upper_bound_m=float(geodesic.max()+h/math.sqrt(2.)),
            candidates=[dict(xyz=p[i,:3].tolist(),geodesic_m=float(geodesic[i]),direct_m=float(direct[i]))
                        for i in np.argsort(geodesic)[::-1][:32]])
        print(gid,{k:v for k,v in report[gid].items() if k!='candidates'})
    (HERE/'survey.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
