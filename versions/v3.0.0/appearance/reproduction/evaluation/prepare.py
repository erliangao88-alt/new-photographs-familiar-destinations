import os,json
from pathlib import Path
import numpy as np
import shapely
ROOT=Path(os.environ.get('VUSFA_ROOT','C:/Users/Public/Robotics/VUSFA'))
def read(path):return json.loads(Path(path).read_bytes())
def field_for(scene,record):
    from vusfa.env.fine_distance_field import CollisionField
    with np.load(Path(record['anchors'])/(scene+'.field.npz')) as v:
        return CollisionField(shapely.from_wkb(v['boundary'].tobytes()),v['vertices'],v['graph'],v['origin'],float(v['spacing']))
