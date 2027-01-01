"""Train relative action scores on matched views and goals from the native room."""
from dataclasses import dataclass
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from .direction_monitor import _anchor_pairs
from .env.fine_env import N_HEADINGS


def _far_pairs(room, meters, included_cells):
    """Counterfactual forward/backward preferences at the specified observation cells."""
    goals = room.goal_pose_indices.tolist()
    far = []
    for cardinal, moves in enumerate(room._legacy_moves):
        cell, cardinal_yaw = divmod(cardinal, 4)
        ahead, behind = moves[:2] // 4
        if cell not in included_cells or ahead == cell or behind == cell:
            continue
        # Only label local choices supported by both real translations.
        # A 2 cm margin is well above the qualified field's 2 mm tolerance.
        forward_gain = meters[cell] - meters[ahead]
        backward_gain = meters[cell] - meters[behind]
        distant = meters[cell] > 1.
        want_forward = np.flatnonzero(distant & (forward_gain > .02) & (backward_gain < -.02))
        want_backward = np.flatnonzero(distant & (backward_gain > .02) & (forward_gain < -.02))
        node = cell * N_HEADINGS + cardinal_yaw * (N_HEADINGS // 4)
        for g_forward in want_forward:
            for g_backward in want_backward:
                far.append((node, goals[g_forward], node, goals[g_backward]))
    return far


def _catalog(room, fixed_goal_index=None):
    """Rows contain (observation A, goal A, observation B, goal B), in anchor IDs."""
    goals = room.goal_pose_indices.tolist()
    reserved = {case['left_node'] // N_HEADINGS for case in _anchor_pairs(room)}
    if fixed_goal_index is None:
        goal_indices = range(len(goals))
        meters = np.array([[room._base_distances[cell, g] for g in goal_indices]
                           for cell in range(room._n_base)])
        far = _far_pairs(room, meters, set(range(room._n_base)) - reserved)
    else:
        if type(fixed_goal_index) is not int or not 0 <= fixed_goal_index < len(goals):
            raise ValueError('Invalid fixed target in the action pair catalog')
        goal_indices = (fixed_goal_index,)
        far = []
    near = []

    for cell in range(room._n_base):
        if cell in reserved:
            continue
        for g in goal_indices:
            if not room._base_distances[cell, g] <= 1.:
                continue
            goal = goals[g]
            heading = goal % N_HEADINGS
            # 30..165 degrees. Smaller errors already qualify for successful
            # STOP; at 180 either direction is equally short.
            for offset in range(2, N_HEADINGS // 2):
                left = cell * N_HEADINGS + (heading + offset) % N_HEADINGS
                right = cell * N_HEADINGS + (heading - offset) % N_HEADINGS
                near.append((left, goal, right, goal))
    if (len(goal_indices) > 1 and not far) or not near:
        raise ValueError('Room lacks action pairs for the configured targets')
    return np.asarray(far, np.int64).reshape(-1, 4), np.asarray(near, np.int64), sorted(reserved)


@dataclass
class _PairRound:
    features: torch.Tensor
    state_rows: torch.Tensor  # [pairs, 2 examples, 4 history frames]
    goal_rows: torch.Tensor   # [pairs, 2 examples]
    provenance: dict
    kind: str = 'mixed'
    stop_rows: torch.Tensor | None = None  # matched aligned histories, same cell and goal

    def __len__(self):
        return len(self.state_rows)


@dataclass
class StageActionPairs:
    far: _PairRound | None
    near: _PairRound
    active_goal_ids: tuple

    def __len__(self):
        return len(self.near) + (len(self.far) if self.far is not None else 0)

    @property
    def provenance(self):
        return dict(schema=2, active_goal_ids=list(self.active_goal_ids),
                    pair_count=len(self), near=self.near.provenance,
                    far=self.far.provenance if self.far is not None else None)


class ActionPairSampler:
    """Independent, stateless-by-round sampler; PPO rollout data is never relabelled."""
    @torch.no_grad()
    def __init__(self, room, vision, cfg):
        protocol = cfg.get('goal_curriculum') or {}
        self.fixed_goal_index = protocol['goal_index'] if protocol.get('mode') == 'fixed' else None
        self.far, self.near, reserved = _catalog(room, self.fixed_goal_index)
        self.turn_stop = cfg.get('direction_objective') == 'turn_stop_far_anchor'
        self.episode_limit = cfg.get('max_episode_steps', 512)
        if self.turn_stop:
            # A yaw offset of h bins needs h-1 correct turns and one STOP.
            offsets = (self.near[:, 0] - self.near[:, 1]) % N_HEADINGS
            self.near = self.near[offsets <= self.episode_limit]
            if not len(self.near):
                raise ValueError('Episode limit too short for turn and STOP examples')
        if room.history_frames != 4:
            raise ValueError('Expected four-frame VUSFA histories')
        self.seed = cfg['seed']
        self.goal_nodes = room.goal_pose_indices.tolist()
        # Rotations at these positions are always possible; every orientation
        # is an existing camera anchor. Encode each needed image only once.
        cells = np.unique(np.concatenate((self.far[:, 0], self.near[:, 0])) // N_HEADINGS)
        # For a cardinal history, a predecessor is usable only when the native
        # inverse move AND the forward move connect the same two poses.
        cardinal = np.arange(len(room._legacy_moves))
        self._predecessors = np.empty((len(cardinal), 2), dtype=np.int64)
        for action in (0, 1):
            prev = room._legacy_moves[:, 1 - action]
            legal = np.isin(prev // 4, cells) & (room._legacy_moves[prev, action] == cardinal)
            self._predecessors[:, action] = np.where(legal, prev, cardinal)
        nodes = cells[:, None] * N_HEADINGS + np.arange(N_HEADINGS)
        goal_views = self.goal_nodes if self.fixed_goal_index is None else [self.goal_nodes[self.fixed_goal_index]]
        self.nodes = np.union1d(nodes.ravel(), goal_views)
        chunks = []
        for start in range(0, len(self.nodes), 32):
            ids = self.nodes[start:start + 32]
            chunks.append(vision(room.rgb[ids]))
        self.features = torch.cat(chunks)
        digest = hashlib.sha256()
        for array in (self.far, self.near, np.asarray(reserved)):
            digest.update(np.asarray(array, dtype='<i8').tobytes())
        self.catalog_info = dict(schema=1, geometry_sha256=digest.hexdigest(),
                                 far_pairs=len(self.far), near_pairs=len(self.near),
                                 held_out_observation_cells=reserved,
                                 history='reset padding, native 15-degree rotations or verified cardinal translations')
        if self.fixed_goal_index is not None:
            self.catalog_info.update(fixed_goal_index=self.fixed_goal_index,
                                     history='reset padding or native 15-degree rotations')

    def round_pairs(self, round_number, count, *, active_goal_ids=None):
        if type(round_number) is not int or round_number < 1:
            raise ValueError('Expected a one-based round number')
        if type(count) is not int or count <= 0 or count % 2:
            raise ValueError('Expected a positive, even pair count')
        if self.fixed_goal_index is not None:
            fixed = (self.fixed_goal_index,)
            if active_goal_ids is not None and tuple(active_goal_ids) != fixed:
                raise ValueError('Action-pair target differs from the configured fixed target')
            active_goal_ids = fixed
        if active_goal_ids is not None:
            active = tuple(active_goal_ids)
            if (not active or len(set(active)) != len(active) or
                    any(type(i) is not int or not 0 <= i < len(self.goal_nodes) for i in active)):
                raise ValueError('Expected distinct active global goal indices')
            allowed = [self.goal_nodes[i] for i in active]
            near = self._stage_stream(self.near, allowed, 'near', round_number, count // 2)
            far = (self._stage_stream(self.far, allowed, 'far', round_number, count // 2)
                   if len(active) > 1 else None)
            return StageActionPairs(far, near, active)
        if not len(self.far):
            raise ValueError('Mixed pair supervision requires two or more goals')
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, round_number, 9071]))
        pair = np.empty((count, 4), np.int64)
        for side, source in enumerate((self.far, self.near)):
            indices = rng.choice(len(source), size=count // 2, replace=count // 2 > len(source))
            pair[side::2] = source[indices]
        return self._histories(pair, rng, round_number, 'mixed')

    def _stage_stream(self, source, allowed, kind, round_number, count):
        usable = source[np.isin(source[:, 1], allowed) & np.isin(source[:, 3], allowed)]
        if not len(usable):
            raise ValueError(f'No {kind} geometry for active goal nodes {allowed}')
        seed = [self.seed, round_number, 9072 if kind == 'near' else 9073]
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        indices = rng.choice(len(usable), size=count, replace=count > len(usable))
        return self._histories(usable[indices], rng, round_number, kind)

    def _histories(self, pair, rng, round_number, kind):
        count = len(pair)
        last = pair[:, (0, 2)]
        # Both examples get the same preceding camera motion. In particular
        # the history's turn direction cannot disclose which correction to make.
        n_rotations = rng.integers(0, 4, size=count)
        if self.turn_stop and kind == 'near':
            remaining_actions = (pair[:, 0] - pair[:, 1]) % N_HEADINGS
            n_rotations = np.minimum(n_rotations, self.episode_limit - remaining_actions)
        turns = rng.choice((-1, 1), size=(count, 3))
        turns[np.arange(3)[None, :] < 3 - n_rotations[:, None]] = 0
        offsets = np.zeros((count, 4), dtype=np.int64)
        offsets[:, :3] = -np.cumsum(turns[:, ::-1], axis=1)[:, ::-1]
        headings = (last[:, :, None] % N_HEADINGS + offsets[:, None, :]) % N_HEADINGS
        history = (last // N_HEADINGS * N_HEADINGS)[:, :, None] + headings
        # Use genuine translation histories on a subset of the far pairs. Both
        # goals get the same completed path and the same four real images.
        far_mask = pair[:, 1] != pair[:, 3]
        far_rows = np.flatnonzero(far_mask & (rng.random(count) < .5))
        direction = rng.integers(0, 2, len(far_rows))
        cardinal = last[far_rows, 0] // (N_HEADINGS // 4)
        for back in range(1, 4):
            prev = self._predecessors[cardinal, direction]
            cardinal = np.where(n_rotations[far_rows] >= back, prev, cardinal)
            history[far_rows, :, 3 - back] = (cardinal * (N_HEADINGS // 4))[:, None]
        goals = pair[:, (1, 3)]
        stop_history = None
        if self.turn_stop and kind == 'near':
            # An independent aligned yaw (-15, 0, +15), with the same real prehistory
            # motion as the two correction views. All last moves were successful
            # rotations or reset padding; the native action mask is all-legal.
            aligned_yaw = (goals[:, 0] + rng.integers(-1, 2, count)) % N_HEADINGS
            stop_history = (last[:, 0, None] // N_HEADINGS * N_HEADINGS
                            + (aligned_yaw[:, None] + offsets) % N_HEADINGS)
        digest = hashlib.sha256()
        digest.update(history.astype('<i8', copy=False).tobytes())
        digest.update(goals.astype('<i8', copy=False).tobytes())
        if stop_history is not None:
            digest.update(stop_history.astype('<i8', copy=False).tobytes())
        provenance = dict(seed=self.seed, round=round_number, pair_count=count,
                          geometry_sha256=self.catalog_info['geometry_sha256'],
                          ordered_history_and_goals_sha256=digest.hexdigest())
        if kind != 'mixed':
            provenance['kind'] = kind
        device = self.features.device
        return _PairRound(self.features,
                          torch.as_tensor(np.searchsorted(self.nodes, history), device=device),
                          torch.as_tensor(np.searchsorted(self.nodes, goals), device=device),
                          provenance, kind,
                          None if stop_history is None else torch.as_tensor(
                              np.searchsorted(self.nodes, stop_history), device=device))


def action_pair_loss(model, pairs, start, stop):
    """Mean of two signed binary logits losses per pair, with strict pair accuracy."""
    if not 0 <= start < stop <= len(pairs.state_rows):
        raise ValueError('Invalid action pair slice')
    frames = pairs.features[pairs.state_rows[start:stop]].flatten(0, 1)
    goal = pairs.features[pairs.goal_rows[start:stop]].flatten(0, 1)
    logits = model.paired_logits(frames, goal[:, None, :].expand(-1, 4, -1))
    logits = logits.reshape(stop - start, 2, 5)
    device = logits.device
    row = torch.arange(stop - start, device=device)
    if pairs.kind == 'mixed':
        near = (row + start) % 2 == 1
    else:
        near = torch.full_like(row, pairs.kind == 'near', dtype=torch.bool)
    first_action = 2 * near.long()
    margin_a = logits[row, 0, first_action] - logits[row, 0, first_action + 1]
    margin_b = logits[row, 1, first_action + 1] - logits[row, 1, first_action]
    margins = torch.stack((margin_a, margin_b), dim=-1)
    correct = (margins.detach() > 0).all(1)
    n = stop - start
    n_far = (n + 1 - start % 2) // 2 if pairs.kind == 'mixed' else (n if pairs.kind == 'far' else 0)
    far_correct, near_correct = torch.stack(((correct & ~near).sum(), (correct & near).sum())).tolist()
    return F.softplus(-margins).mean(), dict(far_correct_pairs=far_correct,
                                             near_correct_pairs=near_correct,
                                             far_pairs=n_far, near_pairs=n - n_far)
