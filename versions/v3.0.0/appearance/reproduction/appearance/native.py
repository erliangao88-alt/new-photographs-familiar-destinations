from pathlib import Path
import sys, os, json, hashlib, argparse
import numpy as np
from PIL import Image
P=Path(os.environ.get('VUSFA_ROOT','C:/Users/Public/Robotics/VUSFA'))
THOR=Path(os.environ.get('VUSFA_THOR_ROOT',str(P.parent/'AI2THOR')))
sys.path.insert(0,str(P))
from vusfa.env.nativebridge.thor_windows import create_controller
from vusfa.env.nativebridge.worker import checked,object_poses,fixed_status
from vusfa.env.nativebridge.fine_worker import pose,xyz
H=Path(__file__).resolve().parent
RECORDS=json.loads((P/'experiments/four_room_single/assets/catalog.json').read_bytes())['rooms']
def make(scene,seg=False,stock=False):
    return create_controller(THOR/'builds/ithor_locobot_v2/AI2THOR.exe' if stock else Path(os.getenv('VUSFA_MATERIAL_PLAYER',H/'player/AI2THOR.exe')),fixed_layout=True,scene=scene,width=224,height=224,gridSize=.25,rotateStepDegrees=90,fieldOfView=90,renderDepthImage=False,renderInstanceSegmentation=seg,agentMode='locobot',applyActionNoise=False,snapToGrid=False)
def teleport(c,row,render=True):
    e=checked(c,'Teleport',position=xyz(row),rotation=dict(x=0.,y=float(row[3]),z=0.),horizon=0,renderImage=render)
    p=np.array(pose(e))
    if np.linalg.norm(p[:3]-row[:3])>.001 or abs((p[3]-row[3]+180)%360-180)>.02: raise ValueError('position mismatch')
    return e
def load(scene):
    room=RECORDS[scene]
    posepath=Path(room['anchors'])/(scene+'.poses.npy')
    poses=np.load(posepath)
    return room,poses
