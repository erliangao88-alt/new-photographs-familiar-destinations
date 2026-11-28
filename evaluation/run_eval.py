"""Collect fresh registered trajectories with the frozen round-1665 policy."""
import argparse
from contextlib import ExitStack, closing
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import zipfile


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
VISION_SHA = "751baea102ae63f0990607883ff819cfe18276d5116605673c5ff7e42e34e945"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_file(path, expected):
    if sha(path) != expected:
        raise ValueError(f"{path.name}: input checksum does not match the experiment")


def make_anchor_features(model, rgb_path, output):
    """Use the same preprocessing, floating-point precision and batch order as the study."""
    import numpy as np
    import torch

    rgb = np.load(rgb_path, mmap_mode="r")
    vectors = np.empty((len(rgb), 2048), dtype=np.float32)
    first = np.array([1740, 1218, 1122, 3324, 2610, 3126, 636, 2076, 2454, 1527,
                      263, 513, 2063, 3471, 159])
    rest = np.flatnonzero(~np.isin(np.arange(len(rgb)), first))
    with torch.inference_mode():
        vectors[first] = model(rgb[first]).numpy()
        for i in range(0, len(rest), 16):
            rows = rest[i:i + 16]
            vectors[rows] = model(rgb[rows]).numpy()
    tmp = output.with_suffix(".tmp.npy")
    np.save(tmp, vectors)
    tmp.replace(output)


def main(args):
    # torch and simulator packages are optional for reading the archived study.
    import numpy as np
    import torch
    sys.path.insert(0, str(args.training_root.resolve()))
    from engine import make_room, run_batch as run_main_actor
    from rollout_loop import run_batch as run_paired
    from native_cache import CachedFeatures, CachedFineService, Store
    from vusfa.environment import WINDOW_ASSETS
    from vusfa.model import VUSFAModel
    from vusfa.rollout import FrozenFeatureCache
    from vusfa.vision import FrozenResNet50

    config_path = args.config or args.training_root / "experiments/kitchen_multigoal/config.json"
    cfg = json.loads(config_path.read_bytes())
    weights = args.vision_weights or Path(os.environ.get("VUSFA_VISION_WEIGHTS", cfg["vision_weights"]))
    if not weights.is_absolute():
        weights = args.training_root / weights
    with zipfile.ZipFile(args.data) as archive:
        reg = json.loads(archive.read("actor_stage/preregistration.json"))
        check_file(args.checkpoint, reg["checkpoint_sha256"])
        check_file(weights, VISION_SHA)
        groups = archive.read("actor_stage/goals.json")
        assignments = archive.read("actor_stage/plan.json")
        field = archive.read("pairwise_kitchen_distances.npy")
        for raw, label in [(groups, "goals"), (assignments, "plan"), (field, "distance")]:
            if hashlib.sha256(raw).hexdigest() != reg[label + "_sha256"]:
                raise ValueError(f"Registration checksum mismatch: {label}")
        if args.swap:
            swaps = json.loads(archive.read("swap_pairs.json"))
            assignments = archive.read("extra_plan.json")
            if hashlib.sha256(assignments).hexdigest() != swaps["plan_sha256"]:
                raise ValueError("Goal-swap plan checksum mismatch")
        jobs = json.loads(assignments)
        nodes = [g["goal"] for g in json.loads(groups)]
        distances = np.load(BytesIO(field))

    if args.limit:
        jobs = jobs[:args.limit]
    baseline = args.method == "actor" and not args.swap
    batch = args.batch or (600 if baseline else 384)
    threads = args.threads or (2 if baseline else 3)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stem = ("extra_" if args.swap else "") + args.method
    trace = out / (stem + ".jsonl")
    if trace.exists():
        raise FileExistsError(f"Choose another output directory; {trace} already exists")

    backbone = FrozenResNet50(weights).eval()
    anchor_features = args.anchor_features or (out / "anchor_resnet.npy")
    if args.anchor_features is None and not anchor_features.exists():
        make_anchor_features(backbone, WINDOW_ASSETS / "anchors/FloorPlan1.rgb.npy", anchor_features)
    check_file(anchor_features, reg["feature_sha256"])
    base = torch.from_numpy(np.load(anchor_features))
    torch.set_num_threads(threads)
    saved = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if saved["round"] != 1665:
        raise ValueError("Expected the frozen evaluation checkpoint at round 1665")
    model = VUSFAModel(cfg).eval()
    model.load_state_dict(saved["model"])
    model.requires_grad_(False)
    del saved

    lanes = batch + (min(batch, 96)*4 if args.method == "sf" else 0)
    with torch.inference_mode(), ExitStack() as stack:
        room = stack.enter_context(closing(make_room(cfg, nodes, lanes, distances)))
        if baseline:
            cache = FrozenFeatureCache(room, backbone, 24, 24576)
        else:
            store = stack.enter_context(closing(Store(out)))
            room._service = CachedFineService(room.scene, store)
            cache = CachedFeatures(room, backbone, 24, 16384, store)
        checks = torch.tensor([0, 513, 1218, 1740, 4079])
        torch.testing.assert_close(cache.get(checks), base[checks], atol=2e-4, rtol=2e-4)
        cache.cache.update(enumerate(base))
        log = stack.enter_context(trace.open("xb"))
        for offset in range(0, len(jobs), batch):
            chunk = jobs[offset:offset+batch]
            if baseline:
                run_main_actor(room, cache, model, chunk, nodes, log)
            else:
                run_paired(room, cache, model, chunk, nodes, log, args.method, batch)
            log.flush()
            print(f"{stem}: {offset+len(chunk)}/{len(jobs)} trials", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("method", choices=["actor", "sf"])
    ap.add_argument("--swap", action="store_true", help="Use the 800 goal-exchange episodes")
    ap.add_argument("--training-root", type=Path, default=PROJECT / "training")
    ap.add_argument("--checkpoint", type=Path, default=PROJECT / "checkpoints/round_01665.pt")
    ap.add_argument("--data", type=Path, default=HERE / "data/audit.zip")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--vision-weights", type=Path)
    ap.add_argument("--anchor-features", type=Path, help="Optional matching precomputed anchor_resnet.npy")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--limit", type=int, help="Only collect this many registered trials (smoke test)")
    options = ap.parse_args()
    for name in ("batch", "threads", "limit"):
        val = getattr(options, name)
        if val is not None and val < 1:
            ap.error(f"--{name} must be positive")
    main(options)
