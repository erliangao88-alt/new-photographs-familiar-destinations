"""Paired first-action diagnostic for the frozen, single-frame Actor.

Set VUSFA_ROOT to the exported training package and VUSFA_CHECKPOINT to
the round 2,500 model.pt file. Install the training package dependencies.
Extract the familiar-room trials and the optional v3 feature download
familiar_visual_features_r2500.zip (required here for fresh predictions). Run

    python -B first_decision.py --data PATH_TO_TRIALS --features PATH_TO_FEATURES

The defaults look beside this script for data, and beside the data for the
four FloorPlan*.features.npy arrays. The program uses CPU inference only.
No simulator, image rendering, training or additional rollouts are required.
For every registered familiar trial the diagnostic reuses the same observation,
goal and categorical quantile. Four encodings isolate the two sources of
latent noise at decision one, before actions can change the observations.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOMS = {"FloorPlan1": 5, "FloorPlan201": 4, "FloorPlan301": 5, "FloorPlan401": 5}
MODEL_SHA256 = "9d06bfc86bcf3944509261fdd72e48090e39fd318957e81ec7c30328098f5a7e"
ACTIONS = ["forward", "backward", "left", "right", "STOP"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_policy():
    root = Path(os.environ["VUSFA_ROOT"]).expanduser().resolve()
    sys.path.insert(0, str(root))
    from experiments.four_room_single.single_frame import SingleFrameVUSFA

    path = Path(os.environ["VUSFA_CHECKPOINT"]).expanduser().resolve()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(digest == MODEL_SHA256, "Unexpected model.pt digest")
    blob = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(blob["round"] == 2500 and blob["config"]["history_frames"] == 1,
            "Expected the round 2500 single-frame policy")
    net = SingleFrameVUSFA(blob["config"])
    net.load_state_dict(blob["model"], strict=True)
    return net.requires_grad_(False).eval()


def open_data(data, name):
    for directory in (data, data / "data"):
        for suffix in ("", ".gz"):
            p = directory / (name + suffix)
            if p.is_file():
                reader = gzip.open if suffix else open
                return reader(p, "rt", encoding="utf-8-sig")
    raise FileNotFoundError(name)


def load_trials(data, features):
    # Preserve plan order even though trajectory rows arrive in finish order.
    X, G, seeds, scenes = [], [], [], []
    observed = {"actor": [], "mean": []}
    for scene, n_goals in ROOMS.items():
        with open_data(data, scene + ".native.jobs.json") as src:
            jobs = [j for j in json.load(src) if j["experiment"] == "known"]
        with open_data(data, scene + ".calibration.json") as src:
            refs = set(json.load(src)["references"])
        expected = {(g, i) for g in refs for i in range(50)}
        keys = [(j["goal"], j["trial"]) for j in jobs]
        require(len(refs) == n_goals and set(keys) == expected and len(keys) == len(expected),
                f"{scene} has unexpected familiar jobs")
        for method in observed:
            rows = {}
            with open_data(data, scene + ".native." + method + ".jsonl") as src:
                for row in map(json.loads, src):
                    if row["experiment"] != "known":
                        continue
                    k = row["goal"], row["trial"]
                    require(k not in rows, f"{scene} {method} duplicate {k}")
                    rows[k] = row
            require(set(rows) == expected, f"Incomplete {scene} {method} control")
            for k, j in zip(keys, jobs):
                r = rows[k]
                require(r["method"] == method and r["scene"] == scene == j["scene"] and
                        r["start"] == j["start"] and r["seed"] == j["seed"],
                        f"Mismatched {scene} {method} trajectory {k}")
                observed[method].append(r["actions"][0])
        vectors = np.load(features / (scene + ".features.npy"), mmap_mode="r", allow_pickle=False)
        require(vectors.ndim == 2 and vectors.shape[1] == 2048 and vectors.dtype == np.float32,
                f"Invalid {scene} feature matrix")
        X.append(vectors[[j["start"] for j in jobs]])
        G.append(vectors[[j["goal"] for j in jobs]])
        seeds.extend(j["seed"] for j in jobs)
        scenes.extend([scene] * len(jobs))
    state = torch.from_numpy(np.concatenate(X))[:, None, :]
    goal = torch.from_numpy(np.concatenate(G))[:, None, :]
    return state, goal, seeds, np.asarray(scenes), observed


def gaussian(keys, width):
    return torch.from_numpy(np.stack([
        np.random.default_rng(k).standard_normal(width, dtype=np.float32) for k in keys
    ]))


def sample(probability, quantiles):
    # All five actions are available at reset, before the first collision.
    cdf = probability.cumsum(1)
    return ((cdf / cdf[:, -1:]) <= quantiles[:, None]).sum(1).numpy()


def diagnostic(probabilities, actions, ix):
    out = {"trials": int(len(ix)), "encodings": {}}
    for name, probs in probabilities.items():
        chosen = actions[name][ix]
        tv = (probs[ix] - probabilities["means"][ix]).abs().sum(1) / 2
        out["encodings"][name] = {
            "changed_vs_means": int(np.count_nonzero(chosen != actions["means"][ix])),
            "mean_total_variation_vs_means": round(float(tv.mean()), 8),
            "mean_stop_probability": round(float(probs[ix, 4].mean()), 8),
            "first_action_counts": dict(zip(ACTIONS, np.bincount(chosen, minlength=5).tolist())),
        }
    return out


@torch.inference_mode()
def compute(data, features):
    model = load_policy()
    x, g, seeds, scenes, observed = load_trials(data, features)
    mu, scale = model.encode(x)
    goal_mu, goal_scale = model.encode(g)
    state_keys, goal_keys = zip(*(np.random.SeedSequence(int(v)).spawn(2) for v in seeds))
    state_noise = scale * gaussian(state_keys, scale.shape[1])
    goal_noise = goal_scale * gaussian(goal_keys, goal_scale.shape[1])
    u = torch.tensor([np.random.default_rng(int(v)).random() for v in seeds], dtype=torch.float64)
    distributions, choices = {}, {}
    for name, ns, ng in (("means", 0, 0), ("state_only", 1, 0),
                         ("goal_only", 0, 1), ("both", 1, 1)):
        scene, psi = model._scene_and_successor(mu + ns * state_noise, goal_mu + ng * goal_noise)
        logits = model.policy_head(model.policy_inputs(scene, psi))
        require(torch.isfinite(logits).all(), "Nonfinite policy logits")
        distributions[name] = logits.softmax(1).double()
        choices[name] = sample(distributions[name], u)

    # Independent check of the mean-input policy through the training forward path.
    train_logits = model(x, g, torch.zeros_like(goal_mu))["logits"]
    forward_actions = sample(train_logits.softmax(1).double(), u)
    errors = {
        "both_vs_recorded_actor": int(np.count_nonzero(choices["both"] != observed["actor"])),
        "means_vs_recorded_mean": int(np.count_nonzero(choices["means"] != observed["mean"])),
        "means_vs_training_forward": int(np.count_nonzero(choices["means"] != forward_actions)),
    }
    require(not any(errors.values()), f"First-action replay mismatches {errors}")
    return {
        "model_sha256": MODEL_SHA256, "round": 2500, "history_frames": 1,
        "protocol": "Paired first decisions on known destinations, 50 starts per destination.",
        "encoding": "State and goal independent Gaussian draws with a shared action quantile across conditions.",
        "scope": "State-only and goal-only variants are first-decision probes. No later outcomes are imputed.",
        "probability_metric": "Mean over starts of half the L1 distance between the five action probabilities and their means-only counterparts.",
        "first_action_mismatches": errors,
        "pooled": diagnostic(distributions, choices, np.arange(len(seeds))),
        "by_room": {room: diagnostic(distributions, choices, np.flatnonzero(scenes == room)) for room in ROOMS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE, help="Directory with extracted familiar trials")
    parser.add_argument("--features", type=Path, help="Directory with four FloorPlan*.features.npy files")
    parser.add_argument("--output", type=Path, default=HERE / "first_decision.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = compute(args.data, args.features or args.data)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(result["pooled"], indent=2))
    print("First-action mismatches", result["first_action_mismatches"])


if __name__ == "__main__":
    main()
