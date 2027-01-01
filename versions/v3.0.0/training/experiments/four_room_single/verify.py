"""Check the committed smoke run, frame and goal IDs, reward boundaries and resume."""
import json
from pathlib import Path

import numpy as np
import torch

from .train import experiment, ROOT, environment
from .targets import targets


def read(path):
    return json.loads(path.read_bytes())


def test_stops(cfg):
    checked = 0
    for scene, items in targets().items():
        room = environment.make_room(cfg, "cpu", scene)
        try:
            distances = np.load(ROOT / "assets" / (scene + ".distances.npy"))
            starts = []
            for g, (pose, _) in enumerate(items):
                near = int(np.flatnonzero((distances[:, g] >= .2) & (distances[:, g] < .8))[0])
                far = int(np.argmax(distances[:, g]))
                assert distances[far, g] > 1
                yaw = pose % 24
                starts.extend([24*near + yaw, 24*near + (yaw+2)%24, 24*far + yaw])
            ids = np.arange(len(starts))
            room.reset(ids, start_indices=starts, goal_indices=ids//3, render=False)
            _, ended, truncated, _ = room.step(np.full(len(starts), 4), lanes=ids)
            assert ended.all() and not truncated.any()
            assert room.last_success[ids].tolist() == [True, False, False] * 5, scene
            checked += len(starts)
        finally:
            room.close()
    return checked


def verify():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    torch.set_num_threads(4)
    cfg = read(ROOT / "config.json")
    prior = read(ROOT.parent / "four_room/config.json")
    assert dict(prior, history_frames=1, goal_catalog="four_room20_single_v1") == cfg
    assert cfg["training_rounds"] == 2500
    run = Path(read(ROOT / "acceptance/runs/latest.json")["run_dir"])
    assert run.resolve().parent == (ROOT / "acceptance/runs").resolve()
    payload = torch.load(run / "latest.pt", weights_only=True, map_location="cpu", mmap=True)
    assert payload["config"] == dict(cfg, training_rounds=1, catalog_sha256=payload["config"]["catalog_sha256"])
    for key in ("model", "sf_teacher"):
        assert payload[key]["encoder.0.weight"].shape == (512, 2048)
        assert all(torch.isfinite(x).all() for x in payload[key].values() if torch.is_tensor(x))
    goal_nodes = []
    for i, (scene, items) in enumerate(targets().items()):
        lanes = payload["room_collectors"][scene]["lanes"]
        assert lanes["history_pose_indices"].shape == (512, 1)
        assert torch.equal(lanes["history_pose_indices"][:, 0], lanes["pose_indices"])
        goal_nodes.extend(4*pose + i for pose, _ in items)
    saved = torch.load(run / "replay/round_00001.rollout.pt", weights_only=True, map_location="cpu", mmap=True)
    assert "one current" in saved["feature_semantics"]
    tr = saved["transitions"]
    for field in ("state", "next_state"):
        rows = tr[field + "_feature_row_ids"]
        assert rows.shape == (8192, 1)
        assert torch.equal(tr[field + "_node_ids"], saved["node_ids"][rows])
    assert torch.equal(tr["goal_index"] // 5, tr["room_index"])
    expected = torch.tensor(goal_nodes)[tr["goal_index"]]
    assert torch.equal(tr["goal_node_id"], expected)
    assert torch.equal(saved["node_ids"][tr["goal_feature_row_id"]], expected)
    assert torch.isfinite(saved["node_features"]).all()
    aux = saved["route_supervision"]
    assert aux["state"].shape == (256, 1, 2048) and torch.isfinite(aux["state"]).all()
    assert all(f.shape == (2048,) for f in aux["goal_features"].values())
    assert (aux["optimal"] & aux["allowed"]).any(dim=1).all()
    print(f"Single-frame data verified, {test_stops(cfg)} independent STOP tests passed.")
    from experiments.four_room import verify as original
    assert original.ROOT == ROOT
    original.verify()


if __name__ == "__main__":
    with experiment():
        verify()
