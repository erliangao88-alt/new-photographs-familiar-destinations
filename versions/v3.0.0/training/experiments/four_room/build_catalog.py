"""Prepare the 20 image goals, geometry and visual checks from qualified native assets."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image, ImageDraw
import shapely
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from vusfa.env.fine_distance_field import CollisionField, verify_distance_fields
from vusfa.env.protocol import sha256
from vusfa.vision import FrozenResNet50

SOURCES = PROJECT.parent / "AI2THOR/pdusf"
KITCHEN = PROJECT / "experiments/kitchen_multigoal/window1218_assets"
ASSETS = HERE / "assets"
REVIEW = HERE / "asset_audit"
TARGETS = {
    "FloorPlan1": [(1740,"Cabinet"),(1218,"Front window"),(1122,"Refrigerator"),
                   (3324,"Storage rack"),(2610,"Stool")],
    "FloorPlan201": [(1944,"Armchair"),(2268,"Dining table"),(4422,"Curtains and lamp"),
                     (3372,"Dark sofa"),(3576,"Television")],
    "FloorPlan301": [(1624,"Bed with laptop"),(1248,"White door"),(1884,"Writing desk"),
                     (396,"Bedroom window"),(330,"Tall dresser")],
    "FloorPlan401": [(2238,"Bathtub and curtain"),(786,"Metal rack"),(1673,"Pedestal sink"),
                     (3150,"Toilet"),(672,"White wall shelves")],
}


def inspect_scene(scene, items, encoder):
    anchors = KITCHEN / "anchors" if scene == "FloorPlan1" else SOURCES / "locobot_vector_rooms_15"
    cardinal = (KITCHEN / "cardinal" if scene == "FloorPlan1" else SOURCES / "locobot_vector_rooms") / (scene+".npz")
    manifest = verify_distance_fields([scene], anchors)["scenes"][scene]
    meta = json.loads((anchors/(scene+".json")).read_bytes())
    images_path, poses_path = (anchors / (scene+ext) for ext in (".rgb.npy", ".poses.npy"))
    for artifact, digest in [(cardinal, meta["legacy_sha256"]), (poses_path, meta["pose_sha256"]),
                             (images_path, meta["rgb_sha256"])]:
        if sha256(artifact) != digest:
            raise ValueError(f"{artifact}: provenance mismatch")
    images = np.load(images_path,mmap_mode="r")
    poses = np.load(poses_path,mmap_mode="r")
    labels = [name for _, name in items]
    ids = np.array([i for i, _ in items],dtype=np.int64)
    goals = poses[ids]
    starts = poses[::24]
    with np.load(anchors/(scene+".field.npz")) as f:
        field = CollisionField(shapely.from_wkb(f["boundary"].tobytes()),f["vertices"],f["graph"],
                               f["origin"],float(f["spacing"]))
    meters = np.column_stack([field.many(starts, np.broadcast_to(g,starts.shape)) for g in goals])
    with np.load(anchors/(scene+".distances.npz")) as ref:
        native_ids = ref["goal_pose_indices"].tolist()
        for j, anchor in enumerate(ids):
            if int(anchor) in native_ids:
                np.testing.assert_array_equal(meters[:,j],ref["distances_m"][:,native_ids.index(int(anchor))])
    with np.load(cardinal) as f:
        edges = f["transitions"][:,0].reshape(-1,4)//4
    euclidean = np.linalg.norm(starts[:,None,[0,2]]-goals[None,:,[0,2]],axis=-1)
    if (not np.isfinite(meters).all() or np.min(meters-euclidean) < -.002 or
            np.max(np.abs(meters[edges]-meters[:,None,:])) > .255 or
            np.max(np.abs(meters[ids//24,range(5)])) > .001):
        raise ValueError(f"{scene}: invalid walk distances")
    nearby = meters<=1.
    eligible = np.repeat(nearby,24,axis=0) & (abs((poses[:,3,None]-goals[:,3]+180)%360-180)<25)
    exclusive = eligible & (eligible.sum(1,keepdims=True)==1)
    if not exclusive.any(0).all():
        raise ValueError("At least one goal has no unambiguous stopping pose")
    adjacent_yaws = (ids[:,None]//24)*24+(ids[:,None]%24+[-1,0,1])%24
    features = torch.nn.functional.normalize(encoder(images[adjacent_yaws.flatten()]),dim=1).reshape(5,3,-1)
    cosine = (features[:,1] @ features[:,1].T).numpy()
    neighbors = ((features[:,[0,2],:] * features[:,1:2,:]).sum(2)).numpy()
    sheet=Image.new("RGB",(5*184,3*204+26),"#f9f6ef")
    draw=ImageDraw.Draw(sheet)
    draw.text((6,6),scene+" | Columns: five recorded targets. Rows: yaw -15, goal yaw, yaw +15 degrees.",fill="#1c2925")
    target_data=[]
    for j, anchor in enumerate(ids):
        for v, view in enumerate(adjacent_yaws[j]):
            x,y=j*184,26+v*204
            sheet.paste(Image.fromarray(images[view]).resize((184,182)),(x,y))
            draw.text((x+3,y+184),f"{labels[j]} | {view}",fill="#152c2b")
        target_data.append(dict(anchor=int(anchor),label=labels[j],pose=goals[j].tolist(),
            rgb_sha256=hashlib.sha256(images[anchor].tobytes()).hexdigest(),
            eligible_positions=int(nearby[:,j].sum()),eligible_poses=int(eligible[:,j].sum()),
            exclusive_poses=int(exclusive[:,j].sum()),distance_quantiles_m=np.quantile(meters[:,j],[.1,.5,.9]).tolist(),
            adjacent_yaw_cosines=neighbors[j].tolist()))
    sheet.save(REVIEW/(scene+"-qualified.jpg"),quality=91)
    distance_path=ASSETS/(scene+".distances.npy")
    np.save(distance_path, meters)
    result=dict(anchors=str(anchors),cardinal=str(cardinal),goal_pose_indices=ids.tolist(),labels=labels,
                distance_sha256=sha256(distance_path),field_sha256=manifest["field"],
                cardinal_sha256=meta["legacy_sha256"],rgb_sha256=meta["rgb_sha256"],pose_sha256=meta["pose_sha256"],
                pose_count=len(poses),position_count=len(starts),targets=target_data,
                shared_success_pose_counts=(eligible.astype(int).T@eligible.astype(int)).tolist(),
                goal_feature_cosines=cosine.tolist())
    return result


def main():
    ASSETS.mkdir(exist_ok=True)
    REVIEW.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    encoder=FrozenResNet50(PROJECT/"assets/vision/candidate_keras_v02_notop.h5")
    catalog=dict(schema=1,room_order=list(TARGETS),distance_limit_m=1.,heading_error_strict_deg=25.,
                 rooms={scene:inspect_scene(scene,items,encoder) for scene,items in TARGETS.items()})
    pending=ASSETS/"catalog.pending.json"
    pending.write_text(json.dumps(catalog,indent=2)+"\n",encoding="utf-8")
    pending.replace(ASSETS/"catalog.json")


if __name__=="__main__":
    main()
