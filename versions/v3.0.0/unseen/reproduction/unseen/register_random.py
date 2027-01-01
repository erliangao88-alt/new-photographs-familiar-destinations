"""Add an independent stratified sample before observing any of its outcomes."""
import numpy as np
from prepare_unseen import HERE,SCENES,OLD,read,write,cosine_scene,route_field

def random_jobs(scene):
    sim,refs,cut=cosine_scene(scene)
    gpath=HERE/(scene+".graph.npz")
    with np.load(gpath) as f:p=f["poses"]
    cells=p[::4]
    field=route_field(scene)
    # Preserve the frozen v2 design seed for the random-panel draw. 1959 is a seed component.
    rng=np.random.default_rng(np.random.SeedSequence([20261204,1959,8861,int(scene[9:])]))
    jobs=[]
    for group,eligible in (("high",sim>=cut),("low",sim<cut)):
        pool=np.flatnonzero(eligible)
        # Sample actual images. Distinct headings in a cell are distinct target images.
        for g in rng.choice(pool,size=min(12,len(pool)),replace=False):
            dist=field.many(cells,np.broadcast_to(p[g],cells.shape))
            euclid=np.linalg.norm(cells[:,[0,2]]-p[g,[0,2]],axis=1)
            legal=np.flatnonzero(np.repeat(dist>1.00001,24))
            for trial,ind in enumerate(rng.choice(legal,size=10,replace=False)):
                cell,head=divmod(int(ind),24)
                jobs.append(dict(scene=scene,reference_room=OLD[scene],protocol="native",arm="random",
                                 group=group,similarity=float(sim[g]),nearest_training=int(refs[g]),
                                 goal=int(g),start=cell*4,heading=head*15,seed=int(rng.integers(0,2**32)),
                                 trial=trial,planned_distance_m=float(dist[cell]),detour=float(dist[cell]/euclid[cell])))
    return jobs

if __name__=="__main__":
    for scene in SCENES:
        matched=[dict(arm="matched",**j) for j in read(HERE/(scene+".native.jobs.json"))]
        random=random_jobs(scene)
        write(HERE/(scene+".fullnative.jobs.json"),matched+random)
        print(scene,len(matched),len(random),flush=True)
