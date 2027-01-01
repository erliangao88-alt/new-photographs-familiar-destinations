"""Capture a cardinal LoCoBot gallery in a private native Player."""
import hashlib
import json
import sys
import os
from pathlib import Path

import numpy as np

THOR = Path(os.environ["VUSFA_THOR_ROOT"]).resolve()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(THOR))
from pdusf.build_vector_rooms import native_room, pose_key, rgb_distance
from pdusf.protocol import NavigationProtocol


def main(scene):
    protocol = NavigationProtocol()
    with native_room(scene, protocol) as ep:
        points = ep.points
        poses = np.array([[p[k] for k in "xyz"] + [float(yaw)] for p in points for yaw in range(0, 360, 90)], np.float32)
        ids = {pose_key(p, yaw): i*4+yaw//90 for i,p in enumerate(points) for yaw in range(0,360,90)}
        n = len(poses)
        rgb = np.lib.format.open_memmap(HERE/(scene+".tmp.rgb.npy"), mode="w+", shape=(n,224,224,3), dtype=np.uint8)
        edges = np.empty((n,4),np.int64)
        for i, row in enumerate(poses):
            start = ep.teleport(points[i//4],float(row[3]))
            rgb[i] = start.frame
            event = ep.controller.step(action="MoveAhead",moveMagnitude=.25,renderImage=False)
            agent = event.metadata["agent"]
            j = ids[pose_key(agent["position"],agent["rotation"]["y"])]
            actual = np.array([agent["position"][k] for k in "xyz"])
            assert np.max(np.abs(actual - poses[j,:3])) < .001
            assert (j != i) == bool(event.metadata["lastActionSuccess"])
            edges[i,0] = j
            if i%100==0:
                print(scene,i,n,flush=True)
        for i in range(n):
            base, yaw = divmod(i,4)
            opposite = base*4+(yaw+2)%4
            edges[i,1] = edges[opposite,0]//4*4+yaw
            edges[i,2] = base*4+(yaw-1)%4
            edges[i,3] = base*4+(yaw+1)%4
        native_actions = ["MoveAhead","MoveBack","RotateLeft","RotateRight"]
        native_samples = []
        for i in np.random.default_rng(1959).choice(n,min(48,n),replace=False):
            for act in range(4):
                ep.teleport(points[i//4],float(poses[i,3]))
                event = ep.controller.step(action=native_actions[act])
                ep.check_layout(event)
                agent = event.metadata["agent"]
                j = ids[pose_key(agent["position"],agent["rotation"]["y"])]
                assert j == edges[i,act]
                native_samples.append(rgb_distance(event.frame, rgb[j]))
        counts = int((edges[:,0]!=np.arange(n)).sum())
        assert counts == protocol.rooms[scene]["grid"]["directedEdgesTraversable"]
        assert np.all(edges[edges[:,0],1][edges[:,0]!=np.arange(n)] == np.arange(n)[edges[:,0]!=np.arange(n)])
        np.savez(HERE/(scene+".graph.npz"), poses=poses, transitions=edges)
        rgb.flush()
        del rgb
        raw = HERE/(scene+".tmp.rgb.npy")
        raw.replace(HERE/(scene+".rgb.npy"))
        (HERE/(scene+".capture.json")).write_text(json.dumps(dict(
            scene=scene,layout=ep.layout,positions=n//4,poses=n,verified_move_ahead_edges=n,
            traversable_directed=counts,sample_action_replays=len(native_samples),
            max_sample_rgb_mae=max(x[0] for x in native_samples),
            max_sample_rgb_fraction_over_8=max(x[1] for x in native_samples),
            player_sha256=protocol.data["player_sha256"],
        ),indent=2))
        print("captured",scene,n,flush=True)

if __name__=="__main__":
    main(sys.argv[1])
