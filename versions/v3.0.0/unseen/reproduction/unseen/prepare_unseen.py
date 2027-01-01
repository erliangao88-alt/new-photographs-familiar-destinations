"""Register unseen-room views, target pairs and starts before policy inference."""
import hashlib
import json
import sys
import time
import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import shapely

HERE=Path(__file__).resolve().parent
EVAL=HERE.parent/"evaluation"
sys.path.insert(0,str(EVAL))
from prepare import read,write,ROOT,positions,yaw
from register import cardinal_distance
from vusfa.env.fine_distance_field import CollisionField
from vusfa.vision import FrozenResNet50

THOR=Path(os.environ["VUSFA_THOR_ROOT"]).resolve()/"pdusf"
SCENES=["FloorPlan"+str(i) for i in (2,3,202,203,302,303,402,403)]
OLD={s:"FloorPlan"+str(1+int(s[9:])//100*100) for s in SCENES}

def route_field(scene):
    field=HERE/(scene+'.field.npz')
    if scene=='FloorPlan202' and not field.exists():
        field=THOR/'locobot_vector_rooms_15'/(scene+'.field.npz')
    with np.load(field) as f:
        return CollisionField(shapely.from_wkb(f['boundary'].tobytes()),f['vertices'],f['graph'],f['origin'],float(f['spacing']))

def prepare_graph(scene,vision):
    if scene=="FloorPlan202":
        src=THOR/"locobot_vector_rooms"/(scene+".npz")
        receipt=read(src.with_suffix(".guide.json"))
        with src.open("rb") as h: assert hashlib.file_digest(h,"sha256").hexdigest()==receipt["audit"]["archive_sha256"]
        with np.load(src) as data:
            np.savez(HERE/(scene+".graph.npz"),poses=data["poses"],transitions=data["transitions"])
            rgb=data["rgb"]
        write(HERE/(scene+".capture.json"),{"scene":scene,"source_sha256":receipt["audit"]["archive_sha256"],"audit":receipt["audit"]})
    else:
        rgb=np.load(HERE/(scene+".rgb.npy"),mmap_mode="r")
    features=np.empty((len(rgb),2048),np.float32)
    for i in range(0,len(rgb),32):
        features[i:i+32]=vision(rgb[i:i+32]).cpu().numpy()
    np.save(HERE/(scene+".features.npy"),features)

def prepare_field(scene):
    if scene=='FloorPlan202':return
    with np.load(HERE/(scene+".survey.npz")) as f:
        diff=int(f["adjacent_edges"])-int(f["native_edges"])
        barriers=read(HERE/(scene+".barriers.json"))["barriers"] if diff else []
        assert len(barriers)*2==diff
        field=CollisionField.construct(f["indices"],f["origin"][[0,2]],float(f["spacing"]),barriers)
        np.savez_compressed(HERE/(scene+".field.npz"),boundary=np.frombuffer(shapely.to_wkb(field.poly),dtype=np.uint8),
                            vertices=field.vertices,graph=field.graph,origin=field.origin,spacing=field.spacing)

def cosine_scene(scene):
    old=OLD[scene]
    feat=np.load(HERE/(scene+".features.npy")).astype(float)
    ref=np.load(EVAL/(old+".reference_features.npy")).astype(float)
    sim=(feat/np.linalg.norm(feat,axis=1)[:,None])@(ref/np.linalg.norm(ref,axis=1)[:,None]).T
    cal=read(EVAL/(old+".calibration.json"))
    refs=np.asarray(cal["references"])
    return sim.max(1),refs[sim.argmax(1)],cal["threshold"]

def register(scene):
    old=OLD[scene]
    sim,refs,cut=cosine_scene(scene)
    graph=HERE/(scene+".graph.npz")
    with np.load(graph) as f: p=f["poses"]
    rng=np.random.default_rng(41680+int(scene[9:]))
    field=route_field(scene)
    grid=cardinal_distance(scene,{"cardinal":graph})
    old_meta=read(ROOT/"experiments/four_room_single/assets/catalog.json")["rooms"][old]
    old_poses=positions(old,old_meta)
    old_d=np.load(EVAL/(old+".distances.npy"))
    candidates=read(EVAL/(old+".native.jobs.json"))
    old_jobs=[j for j in candidates if j["experiment"]=="heldout" and not j["possible_overlap"]]
    native=[]; cardinal=[]; inventory=[]
    for group,eligible in [("high",sim>=cut),("low",sim<cut)]:
        pool=np.flatnonzero(eligible)
        oldgroup=[j for j in old_jobs if j["group"]==group]
        inventory.append(dict(group=group,views=len(pool),cosine_min=float(sim[pool].min()) if len(pool) else None,
                              cosine_median=float(np.median(sim[pool])) if len(pool) else None,
                              cosine_max=float(sim[pool].max()) if len(pool) else None))
        # Keep the first sampled goals and starts stable on expanding the cardinal census.
        first=rng.choice(pool,size=min(24,len(pool)),replace=False)
        for g in first:
            ds=grid[np.arange(len(p))//4,g//4]
            legal=np.flatnonzero((ds>=1)&~((ds<=1)&(yaw(p[:,3],p[g,3])<=25)))
            for t,s in enumerate(rng.choice(legal,size=min(10,len(legal)),replace=False)):
                cardinal.append(dict(scene=scene,reference_room=old,goal=int(g),start=int(s),seed=int(rng.integers(2**32)),
                    protocol="cardinal",group=group,similarity=float(sim[g]),nearest_training=int(refs[g]),trial=t))
        for g in np.setdiff1d(pool,first):
            source=np.random.default_rng(np.random.SeedSequence([41680,int(scene[9:]),int(g)]))
            ds=grid[np.arange(len(p))//4,g//4]
            legal=np.flatnonzero((ds>=1)&~((ds<=1)&(yaw(p[:,3],p[g,3])<=25)))
            for t,s in enumerate(source.choice(legal,size=min(10,len(legal)),replace=False)):
                cardinal.append(dict(scene=scene,reference_room=old,goal=int(g),start=int(s),seed=int(source.integers(2**32)),
                    protocol="cardinal",group=group,similarity=float(sim[g]),nearest_training=int(refs[g]),trial=t))
        # Match old 15-degree disjoint targets on actual cosine in the same pre-calibrated stratum.
        avail=pool.copy()
        targets=sorted({j["goal"] for j in oldgroup})
        pairs=[]
        for og in targets:
            if not len(avail):break
            rows=[j for j in oldgroup if j["goal"]==og]
            g=int(avail[np.argmin(abs(sim[avail]-rows[0]["similarity"]))])
            avail=avail[avail//4!=g//4]
            pairs.append((g,rows))
        if len(pool) and not pairs:
            pairs=[(int(g),[None]*10) for g in rng.choice(pool,size=min(2,len(pool)),replace=False)]
        for g,rows in pairs:
            cells=p[::4]
            distances=field.many(cells,np.broadcast_to(p[g],cells.shape))
            euclid=np.linalg.norm(cells[:,[0,2]]-p[g,[0,2]],axis=1)
            detour=distances/np.maximum(.001,euclid)
            bear=np.degrees(np.arctan2(p[g,0]-cells[:,0],p[g,2]-cells[:,2]))
            # Keep every start above the 1m spatial radius for both scores.
            valid=distances>1.00001
            for t,o in enumerate(rows):
                extra={}
                if o is None:
                    cell=int(rng.choice(np.flatnonzero(valid)))
                    heading=int(rng.integers(24))*15
                    seed=int(rng.integers(2**32))
                else:
                    og,os=o['goal'],o['start']
                    d=float(old_d[os//24,og//24]); vec=old_poses[og,[0,2]]-old_poses[os,[0,2]]
                    ratio=float(d/max(.001,np.linalg.norm(vec)))
                    oldbearing=np.degrees(np.arctan2(*vec))
                    heading=int(round((p[g,3]+old_poses[os,3]-old_poses[og,3])%360))
                    cost=abs(distances-d)/.25 + abs(detour-ratio)/.15 + yaw(bear-heading,oldbearing-old_poses[os,3])/60
                    cell=int(np.argmin(np.where(valid,cost,np.inf)))
                    seed=o["seed"]
                    extra=dict(old_goal=og,old_start=os,old_trial=o["trial"],old_similarity=o["similarity"],old_distance_m=d,
                      old_detour=ratio,bearing_difference_deg=float(yaw(bear[cell]-heading,oldbearing-old_poses[os,3])))
                assert valid[cell]
                native.append(dict(scene=scene,reference_room=old,protocol="native",group=group,similarity=float(sim[g]),
                    nearest_training=int(refs[g]),goal=g,start=cell*4,heading=heading,seed=seed,trial=t,
                    planned_distance_m=float(distances[cell]),detour=float(detour[cell]),**extra))
    write(HERE/(scene+".inventory.json"),dict(scene=scene,reference_room=old,cutoff=cut,groups=inventory))
    write(HERE/(scene+".cardinal.jobs.json"),cardinal)
    write(HERE/(scene+".native.jobs.json"),native)
    print(scene,inventory,"episodes",len(native),len(cardinal),flush=True)

if __name__=="__main__":
    torch.set_num_threads(2)
    vision=None
    pending=set(sys.argv[1:] or SCENES)
    while pending:
        for scene in SCENES:
            if scene not in pending:continue
            # Staged verified galleries can be registered without raw RGB or a survey run.
            if all((HERE/(scene+suffix)).exists() for suffix in (".field.npz",".graph.npz",".features.npy")):
                register(scene)
                pending.remove(scene)
                continue
            special=scene=="FloorPlan202"
            if not (special or (HERE/(scene+".capture.json")).exists()):continue
            if not (HERE/(scene+".features.npy")).exists():
                if vision is None:vision=FrozenResNet50(read(ROOT/"experiments/four_room_single/config.json")["vision_weights"],device="cuda")
                prepare_graph(scene,vision)
            if not (special or (HERE/(scene+".survey.npz")).exists()):continue
            if not (HERE/(scene+".field.npz")).exists():prepare_field(scene)
            register(scene)
            pending.remove(scene)
        if pending:raise FileNotFoundError(f"Capture and survey or stage these rooms before registration: {sorted(pending)}")
