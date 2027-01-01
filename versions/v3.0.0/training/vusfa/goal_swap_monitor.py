"""Measure what the greedy policy does when only the target image is changed."""
import hashlib

import numpy as np
import torch

from .action_pairs import _far_pairs
from .direction_monitor import _anchor_pairs
from .env.fine_env import N_HEADINGS


class GoalSwapMonitor:
    """Use the same qualified moves as the sampler at its reserved observation cells."""

    @torch.no_grad()
    def __init__(self, room, vision, cfg):
        goals = room.goal_pose_indices.tolist()
        goal_indices = {node: index for index, node in enumerate(goals)}
        held_out = {case['left_node'] // N_HEADINGS for case in _anchor_pairs(room)}
        distances = np.array([[room._base_distances[cell, goal] for goal in range(len(goals))]
                              for cell in range(room._n_base)])
        self.cases = [(node, goal_indices[forward], goal_indices[backward])
                      for node, forward, _, backward in _far_pairs(room, distances, held_out)]
        self.history = cfg['history_frames']
        self.goal_nodes = goals
        nodes = sorted({node for node, _, _ in self.cases} | set(goals))
        self.index = {node: index for index, node in enumerate(nodes)}
        self.features = torch.cat([vision(room.rgb[nodes[start:start + 32]])
                                   for start in range(0, len(nodes), 32)]).detach()

    @torch.no_grad()
    def measure(self, model, active_goals):
        active = set(active_goals)
        cases = [c for c in self.cases if c[1] in active and c[2] in active]
        result = dict(pairs=len(cases), observation_cells=len({c[0] // N_HEADINGS for c in cases}),
                      strict_greedy_correct=0, strict_greedy_correct_rate=None,
                      strict_relative_correct_rate=None,
                      geometry_id=hashlib.sha256(repr(cases).encode()).hexdigest())
        if cases:
            nodes, forward, backward = zip(*cases)
            def frames(ids):
                return self.features[[self.index[node] for node in ids], None, :].expand(-1, self.history, -1)

            state = frames(nodes)
            logits = model.paired_logits(torch.cat((state, state)),
                                         frames([self.goal_nodes[i] for i in (*forward, *backward)]))
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError('Nonfinite goal-swap policy scores')
            first, second = logits.chunk(2)
            # Include STOP and both turns. A tie gives no evidence of a goal-dependent decision.
            both = ((first[:, 0] > first[:, 1:].amax(dim=1)) &
                    (second[:, 1] > second[:, (0, 2, 3, 4)].amax(dim=1)))
            relative = (first[:, 0] > first[:, 1]) & (second[:, 1] > second[:, 0])
            correct, ranked = torch.stack((both.sum(), relative.sum())).tolist()
            result.update(strict_greedy_correct=correct, strict_greedy_correct_rate=correct / len(cases),
                          strict_relative_correct_rate=ranked / len(cases))
        elif len(active) > 1:
            raise ValueError('No held-out opposing routes for the active target combination')
        return {'goal_swap_probe': result}
