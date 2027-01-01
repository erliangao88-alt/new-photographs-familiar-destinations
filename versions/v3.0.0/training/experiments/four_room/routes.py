"""Use each room's own navigation certificates to supervise the shared policy."""
from collections import OrderedDict

import numpy as np
import torch

from experiments.kitchen_multigoal.route_dynamic import NativeWitnessPlanner
from experiments.kitchen_multigoal.route_graph import WitnessGraph
from experiments.kitchen_multigoal.route_loss import GROUPS
from experiments.kitchen_multigoal.route_teacher import RouteBatch, RouteSampler


class RoomPlanner(NativeWitnessPlanner):
    def __init__(self, room):
        # The baseline planner resolves its field in the kitchen asset directory.
        # Both scoring and native witness verification must use this room's field.
        self.room = room
        self.field = room.route_field
        self.capacity = 8192
        self.cache = OrderedDict()
        self.native_edges = 0
        self.certified_paths = []
        self.graph = WitnessGraph(room, self.capacity)


def budget_share(total, index, nrooms, round_number):
    base, remainder = divmod(total, nrooms)
    return base + int((index - (round_number - 1)) % nrooms < remainder)


def split_room_rollouts(rollout, nrooms):
    """Slice the contiguous room blocks, leaving potentially large GPU tensors as views."""
    if rollout is None:
        return [None] * nrooms
    room_ids = rollout['room_index'].detach().cpu().numpy()
    if room_ids.ndim != 1 or len(room_ids) == 0 or np.any((room_ids < 0) | (room_ids >= nrooms)):
        raise ValueError('Invalid room IDs in the rollout')
    if np.any(room_ids[:-1] > room_ids[1:]):
        raise ValueError('Expected rollout rows in consecutive room blocks')
    blocks = []
    lo = 0
    for room_index, count in enumerate(np.bincount(room_ids, minlength=nrooms)):
        if count == 0:
            raise ValueError('A room is missing from the rollout')
        hi = lo + int(count)
        views = {k: v[lo:hi] for k, v in rollout.items()
                 if torch.is_tensor(v) and v.ndim and v.shape[0] == len(room_ids)}
        local_goal = views['goal_index'] - 5 * room_index
        if not bool(((local_goal >= 0) & (local_goal < 5)).all()):
            raise ValueError('Goal ID does not belong to the given room')
        views['goal_index'] = local_goal
        blocks.append(views)
        lo = hi
    return blocks


def combine_examples(parts, scenes, round_number, seed):
    """Preserve local pose labels; export unambiguous global goal and pair IDs."""
    if len(parts) != len(scenes):
        raise ValueError('Expected one certified batch for every scene')
    room_meta = {scene: batch.provenance for scene, batch in zip(scenes, parts)}
    group_counts = np.sum([v['group_counts'] for v in room_meta.values()], axis=0).tolist()
    dynamic = {}
    for i, info in enumerate(room_meta.values()):
        for key, value in info.get('dynamic_route', {}).items():
            if key == 'by_goal':
                dynamic.setdefault(key, {}).update({str(i*5+int(g)): v for g, v in value.items()})
            else:
                dynamic[key] = dynamic.get(key, 0) + value
    pair_ids, next_pair = [], 0
    for batch in parts:
        ids = batch.pair_id
        pair_ids.append(torch.where(ids > 0, ids + next_pair, ids))
        next_pair += int(ids.max().item())
    # Interleave rooms before RoundRouteLoss arranges the four supervision kinds.
    # A seeded permutation avoids four successive blocks of single-room gradients.
    size = sum(len(b) for b in parts)
    rng = np.random.default_rng(np.random.SeedSequence([seed, round_number, 12641]))
    order = torch.as_tensor(rng.permutation(size), device=parts[0].state.device)
    def merge(tensors):
        return torch.cat(tensors, dim=0).index_select(0, order)
    features = {key: merge([getattr(b, key) for b in parts])
                for key in ('state', 'goal', 'allowed', 'optimal', 'group', 'comparison')}
    meta = dict(round=round_number, seed=seed, samples=size, visited=sum(m['visited'] for m in room_meta.values()),
                matched_goal_pairs=next_pair, group_counts=group_counts, held_out=False,
                by_room=room_meta, dynamic_route=dynamic)
    return RouteBatch(**features, goal_index=merge([b.goal_index + i*5 for i, b in enumerate(parts)]),
                      pair_id=merge(pair_ids), provenance=meta)


def merged_rates(rows):
    count = sum(x['count'] for x in rows)
    correct = sum(x['correct'] for x in rows)
    return dict(count=count, correct=correct, top1_rate=correct/count if count else None,
                optimal_mass=sum(x['count'] * x['optimal_mass'] for x in rows if x['count'])/count if count else None)


class MultiRoutes:
    def __init__(self, room_group, vision, cfg):
        self.samplers = {}
        self.seed = cfg['seed']
        self.queries = cfg['dynamic_route_queries_per_round']
        self.slots = cfg['dynamic_route_slots_per_round']
        for i, (scene, room) in enumerate(room_group.rooms.items()):
            if room.scene != scene or len(room.goal_pose_indices) != 5:
                raise ValueError(f'Invalid room catalog for {scene}')
            # RouteSampler uses its own room, frozen vision features and spatial holdout.
            local_cfg = dict(cfg, dynamic_route_enabled=False, seed=self.seed + 1009*i)
            sampler = RouteSampler(room, vision, local_cfg)
            if cfg.get('dynamic_route_enabled'):
                sampler.dynamic = RoomPlanner(room)
            self.samplers[scene] = sampler
        if len(self.samplers) != 4:
            raise ValueError('Expected four room-specific route teachers')
        self.scenes = tuple(self.samplers)
        self.catalog_info = dict(schema='four_room_certified_routes_v1', scene_order=list(self.scenes),
            rooms={name: dict(s.catalog_info, goal_anchor_ids=s.goals.tolist())
                   for name, s in self.samplers.items()})

    def geometry_state_dict(self):
        return {scene: dict(catalog=s.catalog_info['geometry_sha256'], goals=s.goals.tolist(),
                            graph=s.geometry_state_dict()) for scene, s in self.samplers.items()}

    def load_geometry_state_dict(self, data):
        if set(data) != set(self.scenes):
            raise ValueError('Checkpoint route rooms disagree with this experiment')
        for scene, sampler in self.samplers.items():
            record = data[scene]
            if record['catalog'] != sampler.catalog_info['geometry_sha256'] or record['goals'] != sampler.goals.tolist():
                raise ValueError(f'Checkpoint route catalog mismatch in {scene}')
            sampler.load_geometry_state_dict(record['graph'])

    def round_pairs(self, round_number, count, *, active_goal_ids, rollout=None):
        nrooms = len(self.samplers)
        if set(active_goal_ids) != set(range(5*nrooms)) or count < 4*nrooms:
            raise ValueError('Expected twenty active goals and at least four certified labels per room')
        parts = []
        local_rollouts = split_room_rollouts(rollout, nrooms)
        for i, sampler in enumerate(self.samplers.values()):
            sampler.dynamic_queries = budget_share(self.queries, i, nrooms, round_number)
            sampler.dynamic_slots = budget_share(self.slots, i, nrooms, round_number)
            n = budget_share(count, i, nrooms, round_number)
            parts.append(sampler.round_pairs(round_number, n, active_goal_ids=range(5),
                                             rollout=local_rollouts[i]))
        return combine_examples(parts, self.scenes, round_number, self.seed)

    def measure_holdout(self, model):
        rows = {scene: sampler.measure_holdout(model) for scene, sampler in self.samplers.items()}
        result = merged_rates(rows.values())
        result['by_group'] = {k: merged_rates([row['by_group'][k] for row in rows.values()]) for k in GROUPS}
        n = sum(v['swap_pairs']['count'] for v in rows.values())
        both = sum(v['swap_pairs']['both_correct'] for v in rows.values())
        result['swap_pairs'] = dict(count=n, both_correct=both, both_correct_rate=both/n if n else None)
        result['by_room'] = rows
        return result
