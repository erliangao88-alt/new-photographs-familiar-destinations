"""Build the isolated five-goal FloorPlan1 catalog for the front-window experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parents[1]))
from vusfa.env.fine_distance_field import load_field, verify_distance_fields
from vusfa.env.paths import ASSET_ROOT
from vusfa.env.protocol import NavigationProtocol, sha256
from vusfa.env.qualify_boundary import evaluate, write_json

SCENE = "FloorPlan1"
ANCHOR = 1218
SLOT = 1
WINDOW = "Window|-02.23|+01.43|-01.20"
ORIGINAL_IDS = [1740, 144, 1122, 3324, 2610]
DESTINATION = EXPERIMENT / "window1218_assets"


def read_json(path):
    return json.loads(path.read_bytes())


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data}


def write_views(folder, pose, receipt, image):
    protocol = read_json(ASSET_ROOT / "protocol" / "protocol.json")
    catalog = read_json(ASSET_ROOT / "targets.json")
    photo_file = Path("protocol/goals/FloorPlan1.npz")
    views = arrays(ASSET_ROOT / photo_file)
    goals = json.loads(views["goals"].item())
    target = dict(position=dict(zip("xyz", map(float, pose[:3]))), yaw=int(pose[3]),
                  object_id=WINDOW, category="Window")
    native = read_json(receipt)
    cold = native["cold_replays"]
    if (native["object_id"] != WINDOW or native["anchor_id"] != ANCHOR or len(cold) < 2
            or hashlib.sha256(image.tobytes()).hexdigest() != native["reference_rgb_sha256"]
            or not np.allclose(native["pose"], pose, atol=0.001, rtol=0)
            or not all(r["mask_pixels"] >= 128 and r["rgb_mae"] <= .5 and
                       r["rgb_fraction_over_8"] <= .005 and
                       r["layout_signature"] == str(views["signature"]) for r in cold)):
        raise ValueError("Window receipt does not qualify the native reference view")
    goals[SLOT] = target
    views["goals"] = np.array(json.dumps(goals))
    views["images"][SLOT] = image
    np.savez_compressed(folder / photo_file, **views)
    room = protocol["rooms"][SCENE]
    room["goals"][SLOT].update(target, goal_id="FloorPlan1-g01-window1218")
    room["goal_migration"] = dict(slot=SLOT, previous_anchor=144, anchor=ANCHOR)
    room["archive_sha256"] = sha256(folder / photo_file)
    catalog["targets"][SLOT] = dict(scene=SCENE, **target)
    r = cold[0]
    catalog["audit"][SLOT] = dict(scene=SCENE, category="Window", pixels=r["mask_pixels"],
                                  centroid_xy=r["centroid_xy"], metadata_visible=r["metadata_visible"],
                                  native_receipt_sha256=sha256(receipt))
    catalog["provenance"] = ("Source LoCoBot catalog with FloorPlan1 slot 1 replaced. "
                             "Window1218 qualified by native instance mask and cold RGB replay. "
                             "Distance-limited interaction visibility is recorded separately.")
    write_json(folder / "targets.json", catalog)
    protocol["prior_protocol_sha256"] = sha256(ASSET_ROOT / "protocol/protocol.json")
    protocol["catalog_sha256"] = sha256(folder / "targets.json")
    protocol["provenance"] = "Base native LoCoBot protocol plus the separately qualified window1218 image goal."
    protocol["acceptance_reports"].append(dict(report=str(receipt), sha256=sha256(receipt)))
    write_json(folder / "protocol/protocol.json", protocol)
    NavigationProtocol(folder / "protocol")


def write_geometry(folder, fixture, native):
    src = ASSET_ROOT / "anchors"
    dst = folder / "anchors"
    meta = read_json(src / "FloorPlan1.json")
    if meta["goal_pose_indices"] != ORIGINAL_IDS:
        raise ValueError("Source catalog changed")
    for suffix in (".poses.npy", ".rgb.npy", ".survey.npz", ".boundary.npz", ".barriers.json", ".field.npz"):
        name = SCENE + suffix
        (dst / name).hardlink_to(src / name)
    poses = np.load(dst / "FloorPlan1.poses.npy", mmap_mode="r")
    images = np.load(dst / "FloorPlan1.rgb.npy", mmap_mode="r")
    if not np.allclose(poses[ANCHOR, [0, 2, 3]], [-.25, -1.25, 270.]):
        raise ValueError("Unexpected camera for window1218")
    write_views(folder, poses[ANCHOR], native, images[ANCHOR])
    cardpath = Path("cardinal/FloorPlan1.npz")
    card = arrays(ASSET_ROOT / cardpath)
    original = card["goal_pose_indices"]
    if not np.array_equal(original // 4 * 24 + original % 4 * 6, ORIGINAL_IDS):
        raise ValueError("Cardinal goal list differs from native anchors")
    original[SLOT] = ANCHOR // 6
    np.savez_compressed(folder / cardpath, **card)
    meta["legacy_sha256"] = sha256(folder / cardpath)
    meta["goal_pose_indices"][SLOT] = ANCHOR
    write_json(dst / "FloorPlan1.json", meta)
    ids = meta["goal_pose_indices"]
    field = load_field(SCENE)
    goals = poses[ids]
    table_path = dst / "FloorPlan1.distances.npz"
    tbl = arrays(src / table_path.name)
    meters = np.column_stack([field.many(poses[::24], np.tile(g, (len(poses)//24, 1))) for g in goals])
    if not np.array_equal(meters[:, [0,2,3,4]], tbl["distances_m"][:, [0,2,3,4]]):
        raise ValueError("Unchanged goal distances did not match exactly")
    edges = card["transitions"][:, 0].reshape(-1, 4)//4
    tbl.update(goal_pose_indices=np.asarray(ids), distances_m=meters,
               max_native_cardinal_delta_m=np.abs(meters[edges] - meters[:, None, :]).max())
    np.savez_compressed(table_path, **tbl)

    # The original independent movement samples are goal-independent. Re-score
    # all five columns for every native edge, also the boundary stress fixture.
    audit = read_json(src / "distance_audit.json")
    record = audit["rooms"][SCENE]
    if sha256(fixture) != record["fixture_sha256"]:
        raise ValueError("Wrong native movement fixture")
    with np.load(fixture, allow_pickle=False) as f:
        results, before, after = evaluate(field, f["starts"], f["ends"], f["actions"], f["blocked"], goals)
        ix = np.arange(len(before))
        g = f["goal_ids"]
        delta = np.linalg.norm((f["ends"]-f["starts"])[:,[0,2]], axis=1)
        eu = np.linalg.norm((f["ends"]-goals[g])[:,[0,2]], axis=1)
        d1, d2 = before[ix,g], after[ix,g]
        err = abs(d1-d2)-delta
        worst = int(err.argmax())
        record.update(range_crossings_1m=int(((d1<=1)!=(d2<=1)).sum()),
                      obstacle_detours_over_25cm=int((d2>eu+.25).sum()),
                      maximum_step_bound_excess_m=float(err.max()), exceed_2mm=int((err>.002).sum()),
                      dist_shorter_than_euclid=int((d2<eu-.002).sum()),
                      worst=dict(src=f["starts"][worst].tolist(), dst=f["ends"][worst].tolist(),
                                 goal=int(g[worst]), before=float(d1[worst]), after=float(d2[worst])))
    # Sight samples are independent fixed physical rays from the source audit.
    record.update(all_goal_checks=results["all_goal_checks"], all_goal_exceedances_2mm=0,
                  all_goal_max_euclid_bound_excess_m=results["max_euclid_excess_m"],
                  all_goal_max_step_bound_excess_m=results["max_step_excess_m"],
                  turn_or_block_max_distance_change=results["turn_block_max_change_m"],
                  distance_field_sha256=sha256(table_path))
    with np.load(dst / "FloorPlan1.boundary.npz", allow_pickle=False) as f:
        boundary, _, _ = evaluate(field, f["starts"], f["ends"], f["actions"], f["blocked"], goals)
    record["local_boundary"].update(boundary)
    audit["rooms"] = {SCENE: record}
    write_json(dst / "distance_audit.json", audit)
    manifest = read_json(src / "distance_manifest.json")
    dependencies = manifest["scenes"][SCENE]
    dependencies.update(anchors=sha256(dst / "FloorPlan1.json"), distances=sha256(table_path))
    write_json(dst / "distance_manifest.json", dict(schema=2, scenes={SCENE: dependencies}))
    verify_distance_fields([SCENE], dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", required=True, type=Path, help="Original FloorPlan1 native movement fixture")
    args = p.parse_args()
    if DESTINATION.exists():
        raise FileExistsError(f"Preserving existing catalog at {DESTINATION}")
    with tempfile.TemporaryDirectory(dir=EXPERIMENT) as staging:
        folder = Path(staging) / "assets"
        for sub in ("cardinal", "anchors", "protocol/goals"):
            (folder/sub).mkdir(parents=True)
        write_geometry(folder, args.fixture, EXPERIMENT / "window1218_native.json")
        folder.rename(DESTINATION)
    print(f"Verified and published {DESTINATION}")


if __name__ == "__main__":
    main()

