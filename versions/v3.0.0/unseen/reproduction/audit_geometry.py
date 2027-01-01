"""Recompute every 15-degree walking distance from the released collision fields."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(os.environ["VUSFA_ROOT"]).resolve()))
from vusfa.env.fine_distance_field import CollisionField


def audit(scene):
    with np.load(ROOT / "geometry" / (scene + ".field.npz")) as f:
        field = CollisionField(shapely.from_wkb(f["boundary"].tobytes()),
                               f["vertices"], f["graph"], f["origin"], float(f["spacing"]))
    with np.load(ROOT / "geometry" / (scene + ".npz")) as f:
        poses = f["poses"]
    episodes = frames = 0
    max_error = 0.
    with gzip.open(ROOT / "traces" / (scene + ".native.jsonl.gz"), "rt", encoding="utf8") as stream:
        for r in map(json.loads, stream):
            path = np.asarray(r["poses_xzyaw"], dtype=np.float32)
            xz, index = np.unique(path[:, :2], axis=0, return_inverse=True)
            query = np.zeros((len(xz), 4), dtype=np.float32)
            query[:, [0, 2]] = xz
            target = poses[r["goal"]]
            d = field.many(query, np.broadcast_to(target, query.shape))[index]
            saved = np.asarray(r["distances_m"])
            assert len(d) == len(saved) == len(r["actions"]) + 1
            max_error = max(max_error, float(np.abs(d - saved).max()))
            for radius in [1., .5, .25]:
                assert np.array_equal(d <= radius, saved <= radius)
            # A failed translation is temporarily masked until a successful
            # motion. The two blocked directions can be masked together.
            forbidden = set()
            for action, jump in zip(r["actions"], np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)):
                assert action not in forbidden
                if action < 2 and jump < .001:
                    forbidden.add(action)
                elif action < 4:
                    forbidden.clear()
            episodes += 1
            frames += len(d)
    assert max_error < 0.0001
    return dict(episodes=episodes, poses=frames, max_abs_distance_error_m=max_error)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT / "checks" / "geometry_audit.json")
    out = ap.parse_args().output
    totals = {f"FloorPlan{i}": audit(f"FloorPlan{i}") for i in (2, 3, 202, 203, 302, 303, 402, 403)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(totals, indent=2) + "\n", encoding="utf8")
    print(json.dumps(totals))
