"""Standalone entry point for the one-frame four-room experiment."""
import argparse
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch
import json

from experiments.four_room import environment, routes, train as base
from vusfa import model
from .single_frame import SingleFrameRoutes, SingleFrameVUSFA, pack_single_frame
from .targets import ROOT, targets

baseline_validate = base.validate


def validate(cfg):
    if cfg.get("history_frames") != 1 or cfg.get("goal_catalog") != "four_room20_single_v1":
        raise ValueError("Wrong architecture or target catalog for the single-frame experiment")
    # Check all common optimizer, observation and geometry rules on a copy.
    # The original kitchen validator only recognizes its own input width.
    baseline_validate(dict(cfg, history_frames=4))
    source = json.loads((ROOT / "assets/catalog.json").read_bytes())
    if source["room_order"] != cfg["scenes"]:
        raise ValueError("Catalog and room order differ")
    for scene, items in targets().items():
        record = source["rooms"][scene]
        if list(zip(record["goal_pose_indices"], record["labels"])) != items:
            raise ValueError(f"Targets do not match the single-frame catalog for {scene}")


@contextmanager
def experiment():
    """Bind the existing four-room runner only inside this process."""
    kitchen = tuple(index for index, _ in targets()["FloorPlan1"])
    with ExitStack() as stack:
        for owner, name, value in (
            (base, "ROOT", ROOT),
            (base, "validate", validate),
            (base, "pack_multiroom", pack_single_frame),
            (environment, "ASSET_ROOT", ROOT / "assets"),
            (environment, "WINDOW_GOAL_POSE_INDICES", kitchen),
            (model, "VUSFAModel", SingleFrameVUSFA),
            (routes, "RouteSampler", SingleFrameRoutes),
        ):
            stack.enter_context(patch.object(owner, name, value))
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "verify"])
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.mode == "verify" and args.resume:
        parser.error("Acceptance always starts with new weights")
    with experiment():
        print("VUSFA 单帧实验 | 当前观测 1 张 + 目标图 1 张 | 四房间共享网络", flush=True)
        base.run(args.mode, resume=args.resume)


if __name__ == "__main__":
    main()
