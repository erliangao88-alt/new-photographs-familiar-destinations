"""Fixed near-goal images for measuring whether the policy distinguishes opposite turns."""
import hashlib

import torch

from .env.fine_env import N_HEADINGS
from .rollout import masked_distribution


def _anchor_pairs(room, active_goal_indices=None):
    # Match by native walking distance, not Euclidean distance through walls.
    # At each position the goal and absolute angle error are identical; the
    # corresponding correction is left for goal yaw + angle, right for yaw - angle.
    cases = []
    goals = room.goal_pose_indices.tolist()
    selected = tuple(range(len(goals))) if active_goal_indices is None else tuple(active_goal_indices)
    if (not selected or len(set(selected)) != len(selected) or
            any(type(g) is not int or not 0 <= g < len(goals) for g in selected)):
        raise ValueError('Expected distinct valid targets for the direction probe')
    for goal_index in selected:
        goal_node = goals[goal_index]
        goal_cell, goal_heading = divmod(goal_node, N_HEADINGS)
        distances = {cell: distance for (cell, index), distance in room._base_distances.items()
                     if index == goal_index and 0. < distance <= 1. and cell != goal_cell}
        cells = [(goal_cell, 0.)]
        for desired in (.5, .9):
            if distances:
                cell = min(distances, key=lambda cell: (abs(distances[cell]-desired), cell))
                cells.append((cell, distances.pop(cell)))
        for cell, distance in cells:
            for offset in (2, 3, 4):     # 30, 45, 60 degrees, outside STOP's 25° tolerance
                left = cell*N_HEADINGS + (goal_heading+offset) % N_HEADINGS
                right = cell*N_HEADINGS + (goal_heading-offset) % N_HEADINGS
                cases.append(dict(goal_index=goal_index, goal_node=goal_node, distance_m=distance,
                                  error_deg=15*offset, left_node=left, right_node=right))
    return cases


def summarize_turn_pairs(p_left_pose, p_right_pose, previous, *, geometry_id=None):
    """Categorical pure probabilities for the two poses in each matched pair."""
    left_margin = p_left_pose[:, 2] - p_left_pose[:, 3]
    right_margin = p_right_pose[:, 3] - p_right_pose[:, 2]
    left_top = p_left_pose[:, 2] > p_left_pose[:, [0, 1, 3, 4]].amax(1)
    right_top = p_right_pose[:, 3] > p_right_pose[:, [0, 1, 2, 4]].amax(1)
    stats = dict(pairs=len(left_margin), geometry_id=geometry_id,
                 need_left_p_left=float(p_left_pose[:, 2].mean()),
                 need_left_p_right=float(p_left_pose[:, 3].mean()),
                 need_right_p_right=float(p_right_pose[:, 3].mean()),
                 need_right_p_left=float(p_right_pose[:, 2].mean()),
                 left_margin=float(left_margin.mean()), right_margin=float(right_margin.mean()),
                 need_left_prefers_left_count=int((left_margin > 0).sum()),
                 need_right_prefers_right_count=int((right_margin > 0).sum()),
                 need_left_prefers_left_rate=float((left_margin > 0).float().mean()),
                 need_right_prefers_right_rate=float((right_margin > 0).float().mean()),
                 need_left_tie_rate=float((left_margin == 0).float().mean()),
                 need_right_tie_rate=float((right_margin == 0).float().mean()),
                 strict_pair_rate=float(((left_margin > 0) & (right_margin > 0)).float().mean()),
                 five_way_strict_pair_count=int((left_top & right_top).sum()),
                 five_way_left_top_count=int(left_top.sum()), five_way_right_top_count=int(right_top.sum()))
    # A weak/indifferent initial policy need not raise an alarm. Record persistent
    # wrong-way preferences, declines in correct-vs-wrong margin and starvation.
    # All thresholds are in pure probability units; they only label telemetry.
    previous = (previous or {}).get('turn_probe', {})
    if previous.get('pairs') != stats['pairs'] or previous.get('geometry_id') != geometry_id:
        previous = {}
    streaks = {}
    for direction in ('left', 'right'):
        key = direction + '_margin'
        count = f'need_{direction}_prefers_{direction}_count'
        conditions = {
            direction + '_wrong_preference': stats[key] <= -.02,
            direction + '_declining_margin': key in previous and previous[key]-stats[key] >= .005,
            # Comparing exact counts on identical cases avoids roundoff in a
            # one-case decrease of a fraction such as 1/45.
            direction + '_declining_preference_rate': count in previous and previous[count]-stats[count] >= 1,
            direction + '_low_probability': stats[f'need_{direction}_p_{direction}'] <= .01}
        for name, active in conditions.items():
            streaks[name] = previous.get('streaks', {}).get(name, 0)+1 if active else 0
    stats['streaks'] = streaks
    stats['alert_reasons'] = [name for name, count in streaks.items() if count >= 3]
    stats['alert'] = bool(stats['alert_reasons'])
    return stats


class TurnDirectionMonitor:
    """Encode immutable anchor images once, independently of training cache and RNG."""
    @torch.no_grad()
    def __init__(self, room, vision, active_goal_indices=None, *, include_aligned=False):
        self.cases = _anchor_pairs(room, active_goal_indices)
        keys = sorted((c['goal_node'], c['left_node'], c['right_node']) for c in self.cases)
        self.geometry_id = hashlib.sha256(repr((getattr(room, 'scene', None), keys)).encode()).hexdigest()
        keys_to_encode = ['goal_node', 'left_node', 'right_node']
        if include_aligned:
            # Three held-out positions, each with three eligible headings: -15, 0, +15.
            for case in self.cases:
                cell = case['left_node'] // N_HEADINGS
                heading = (case['goal_node'] + case['error_deg']//15 - 3) % N_HEADINGS
                case['aligned_node'] = cell*N_HEADINGS + heading
            keys_to_encode.append('aligned_node')
        nodes = sorted({case[k] for case in self.cases for k in keys_to_encode})
        # All nodes are existing offline RGB anchors. No simulator, reset, data
        # augmentation, visual cache eviction or policy sampling is involved.
        features = torch.cat([vision(room.rgb[nodes[start:start+16]]) for start in range(0, len(nodes), 16)])
        index = {node: i for i, node in enumerate(nodes)}
        def frames(key):
            ids = [index[case[key]] for case in self.cases]
            return features[ids, None, :].expand(-1, room.history_frames, -1)
        self.state = torch.cat((frames('left_node'), frames('right_node')))
        self.goal = frames('goal_node').repeat(2, 1, 1)
        self.aligned = frames('aligned_node') if include_aligned else None

    @torch.no_grad()
    def measure(self, model, previous_metrics=None, active_goals=None):
        state, goal, cases, geometry_id = self.state, self.goal, self.cases, self.geometry_id
        aligned = self.aligned
        if active_goals is not None:
            active = set(active_goals)
            if not active.issubset({case['goal_index'] for case in cases}):
                raise ValueError('Missing direction probe views for an active target')
            selected = [i for i, case in enumerate(cases) if case['goal_index'] in active]
            if not selected:
                raise ValueError('No direction probe views for the active targets')
            if len(selected) < len(cases):
                indices = selected + [i + len(cases) for i in selected]
                state, goal = state[indices], goal[indices]
                if aligned is not None:
                    aligned = aligned[selected]
                cases = [cases[i] for i in selected]
                geometry_id = hashlib.sha256(repr((geometry_id, selected)).encode()).hexdigest()
        epsilon = state.new_zeros((len(state), model.feature_dim))
        out = model(state, goal, epsilon=epsilon)
        logits = out['logits']
        # Both poses use a fresh-start mask. Compare pure policy, without any
        # extra probability supplied by the behavior-time turn exploration.
        probabilities = masked_distribution(logits, torch.ones_like(logits, dtype=torch.bool)).probs
        left, right = probabilities.cpu().chunk(2)
        stats = summarize_turn_pairs(left, right, previous_metrics, geometry_id=geometry_id)
        if aligned is not None:
            scores = model(aligned, goal[:len(cases)], epsilon=epsilon[:len(cases)])['logits']
            stats['aligned_stop_views'] = len(scores)
            stats['aligned_stop_top_count'] = int((scores[:, 4] > scores[:, :4].amax(1)).sum())
            stats['aligned_stop_probability'] = float(scores.softmax(-1)[:, 4].mean())
        stats['cases'] = [dict(**case, need_left_p_left=float(l[2]), need_left_p_right=float(l[3]),
                              need_right_p_left=float(r[2]), need_right_p_right=float(r[3]))
                          for case, l, r in zip(cases, left, right)]
        return dict(turn_probe=stats)
