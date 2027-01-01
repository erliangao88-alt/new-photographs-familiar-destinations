"""Single-image VUSFA with the existing four-room actor, value and SF heads."""
import numpy as np
import torch
from torch import nn

from experiments.four_room.collection import pack_multiroom
from experiments.kitchen_multigoal.route_teacher import RouteBatch, RouteSampler
from vusfa.model import VUSFAModel


class SingleFrameVUSFA(VUSFAModel):
    def __init__(self, config):
        if config.get("history_frames") != 1:
            raise ValueError("This experiment accepts a single current observation")
        # The legacy constructor checks for four frames. Preserve its downstream
        # initialization, replacing the projection before any model or optimizer use.
        super().__init__(dict(config, history_frames=4))
        self.history_frames = 1
        self.encoder[0] = nn.Linear(2048, 512)

    def encode(self, features):
        if features.ndim != 3 or tuple(features.shape[1:]) != (1, 2048):
            raise ValueError(f"Expected a single [B,1,2048] observation, got {features.shape}")
        return self.encoder(features[:, 0]).chunk(2, dim=-1)


class SingleFrameRoutes(RouteSampler):
    """Use the current pose for static, visited, paired and spatially held-out labels."""
    @torch.no_grad()
    def _batch(self, rows, rng, rollout, visit_data, metadata, holdout=False):
        node, goal, group, pair, visit = (np.asarray(col, np.int64) for col in zip(*rows))
        # Dynamic nodes have no entry in the anchor bank. Fill them only from
        # their actual on-policy observations below.
        actual = np.flatnonzero(visit >= 0)
        anchors = np.flatnonzero(visit < 0)
        bank = self.vision_features
        device = bank.device
        def ids(x):
            return torch.as_tensor(x, device=device, dtype=torch.long)

        state = bank.new_empty((len(rows), 1, 2048))
        state[ids(anchors), 0] = bank[ids(node[anchors])]
        target = bank[ids(self.goals[goal])][:, None, :]
        code = np.empty(len(rows), dtype=np.int64)
        code[anchors] = self.labels[node[anchors], goal[anchors]]
        allowed = torch.ones((len(rows), 5), dtype=torch.bool, device=device)
        if len(actual):
            selected = visit[actual]
            code[actual] = visit_data[1][selected]
            state[ids(actual)] = rollout['state'][ids(selected)]
            allowed[ids(actual)] = rollout['allowed'][ids(selected)]
        optimal = torch.as_tensor((code[:, None] & (1 << np.arange(5))) != 0, device=device)
        if not bool(optimal.any(1).all()) or bool((optimal & ~allowed).any()):
            raise RuntimeError("Invalid single-frame route label or action mask")

        comparison = allowed.clone()
        certificates = metadata.pop("_dynamic_by_index", {})
        for i in actual:
            cert = certificates.get(int(visit[i]))
            if cert is None:
                continue
            comparison[i] = torch.as_tensor(
                [bool(cert.competitors & (1 << a)) for a in range(5)], device=device)
            dynamic = metadata["dynamic_route"]
            dynamic["selected"] += 1
            dynamic["full" if cert.complete else "partial"] += 1
        provenance = dict(metadata, samples=len(rows), visited=len(actual),
                          matched_goal_pairs=int(pair.max(initial=0)),
                          group_counts=np.bincount(group, minlength=4).tolist(), held_out=holdout)
        return RouteBatch(state, target, allowed, optimal, ids(group), ids(goal),
                          provenance, ids(pair), comparison)


def pack_single_frame(rollout):
    for name in ("state", "next_state", "goal"):
        if tuple(rollout.tensors[name].shape[1:]) != (1, 2048):
            raise ValueError(f"{name} did not contain exactly one ResNet feature")
    record = pack_multiroom(rollout)
    record["feature_semantics"] = "one current ResNet vector and one fixed goal vector per decision"
    return record
