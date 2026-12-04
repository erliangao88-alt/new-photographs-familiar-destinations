"""Passive rollout diagnostics: cached geometry only, no RNG, model or simulator calls.

These records are observations, never inputs to the training objective. A timeout's
observed discounted reward is explicitly distinguished from a complete return.
"""
import math

import numpy as np
import torch

from .env.fine_env import POTENTIAL_REWARD_VERSION, potential_reward_components


# One CPU tensor makes ongoing episode diagnostics checkpointable without Python
# objects or extra random state. Columns 6:11 and 11:16 follow the five actions.
EPISODE_DIAGNOSTIC_WIDTH = 28
DISCOUNTED, WEIGHT, START_DISTANCE, START_HEADING, PATH, BLOCKED = range(6)
DISTANCE_REWARD, HEADING_REWARD, STEP_REWARD, STOP_REWARD, UNACCOUNTED = range(16, 21)
START_NODE, START_POSE, RECORDED_STEPS, COMPLETE_PREFIX = 21, 22, 26, 27
# Checkpoint identity distinguishes the two reward protocols. They reuse these
# accumulator columns without enlarging every ongoing episode snapshot.
_POTENTIAL_COMPONENTS = {'base': 16, 'shaping': 17, 'unaccounted': UNACCOUNTED}
NEAR_CORRECTING_TURNS = 18
_LEGACY_COMPONENTS = {'distance': DISTANCE_REWARD, 'heading': HEADING_REWARD,
                      'step': STEP_REWARD, 'stop_bonus': STOP_REWARD, 'unaccounted': UNACCOUNTED}


def _component_columns(record):
    return _POTENTIAL_COMPONENTS if 'reward_base' in record else _LEGACY_COMPONENTS


def _cpu(value):
    return value.detach().to(device='cpu', copy=True)


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _cached_poses(room, nodes):
    """Read existing arrays directly; do not call room/service geometry methods."""
    result = np.full((len(nodes), 4), np.nan, dtype=np.float64)
    anchors = getattr(room, '_anchors', None)
    cells = getattr(room, '_cells', {})
    if anchors is None:
        return result
    for i, node in enumerate(nodes):
        node = int(node)
        if 0 <= node < len(anchors):
            result[i] = anchors[node]
        elif node // 24 in cells:
            result[i, :3] = cells[node // 24]
            result[i, 3] = (node % 24) * 15.
    return result


def _cached_distances(room, nodes, goals):
    bases = getattr(room, '_base_distances', {})
    dynamic = getattr(room, '_distances', {})
    return np.asarray([bases.get((int(n)//24, int(g)),
                       dynamic.get((int(n)//24, int(g)), np.nan))
                       for n, g in zip(nodes, goals)], dtype=np.float64)


def transition_diagnostics(room, before_ids, next_ids, goal_indices, goal_nodes,
                           before_steps, actions, rewards, hit):
    """Call AFTER step: it has already populated both distance cache entries.

    Missing fixture/cache geometry is represented by NaN, never queried or
    substituted. The decomposition follows the room's active reward protocol.
    """
    before_ids, next_ids = _cpu(before_ids), _cpu(next_ids)
    goal_indices, goal_nodes = _cpu(goal_indices), _cpu(goal_nodes)
    before_steps, actions = _cpu(before_steps), _cpu(actions)
    before = before_ids[:, -1].numpy()
    after = next_ids[:, -1].numpy()
    gi = goal_indices.numpy()
    pose = _cached_poses(room, before)
    next_pose = _cached_poses(room, after)
    goal_pose = _cached_poses(room, goal_nodes.numpy())
    distance = _cached_distances(room, before, gi)
    next_distance = _cached_distances(room, after, gi)
    heading = np.abs((pose[:, 3]-goal_pose[:, 3]+180.) % 360.-180.)
    next_heading = np.abs((next_pose[:, 3]-goal_pose[:, 3]+180.) % 360.-180.)
    known = np.isfinite(next_distance) & np.isfinite(next_heading)
    if getattr(room, 'reward_version', None) == POTENTIAL_REWARD_VERSION:
        base, shaping, phi, next_phi = potential_reward_components(
            distance, heading, next_distance, next_heading, actions.numpy() == 4, gamma=room.gamma)
        base = np.where(known, base, np.nan)
        parts = dict(reward_base=base, reward_shaping=shaping, potential_before=phi, potential_after=next_phi)
        component_sum = base + shaping
    else:
        near = next_distance <= 1.
        success = _cpu(room.last_success).numpy().astype(bool)
        distance_reward = distance-next_distance
        heading_reward = np.where(known, near*np.deg2rad(heading-next_heading), np.nan)
        step_reward = np.full(len(actions), getattr(room, 'step_reward', np.nan))
        stop_bonus = .5*getattr(room, 'success_reward', np.nan)*(
            ((actions.numpy() == 4) & near).astype(float)+success)
        stop_bonus = np.where(known, stop_bonus, np.nan)
        parts = dict(reward_distance=distance_reward, reward_heading=heading_reward,
                     reward_step=step_reward, reward_stop_bonus=stop_bonus)
        component_sum = distance_reward+heading_reward+step_reward+stop_bonus
    records = dict(state_node_ids=before_ids, next_state_node_ids=next_ids,
                   goal_index=goal_indices, goal_node_id=goal_nodes,
                   lane_id=torch.arange(len(actions), dtype=torch.long),
                   episode_step_before=before_steps, episode_step_after=_cpu(room.steps),
                   state_pose=torch.from_numpy(pose), next_pose=torch.from_numpy(next_pose),
                   goal_pose=torch.from_numpy(goal_pose),
                   distance_before=torch.from_numpy(distance), distance_after=torch.from_numpy(next_distance),
                   heading_before=torch.from_numpy(heading), heading_after=torch.from_numpy(next_heading),
                   reward_unaccounted=_cpu(rewards).double()-torch.from_numpy(component_sum),
                   path_increment=torch.from_numpy(np.linalg.norm(next_pose[:, [0, 2]]-pose[:, [0, 2]], axis=1)))
    records.update({key:torch.from_numpy(value) for key,value in parts.items()})
    return records


def accumulate_episode_diagnostics(accumulator, record, actions, rewards, hit, gamma):
    actions, rewards, hit = _cpu(actions), _cpu(rewards).double(), _cpu(hit).double()
    starts = record['episode_step_before'] == 0
    if bool(starts.any()):
        accumulator[starts] = 0.
        accumulator[starts, WEIGHT] = 1.
        accumulator[starts, START_DISTANCE] = record['distance_before'][starts]
        accumulator[starts, START_HEADING] = record['heading_before'][starts]
        accumulator[starts, START_NODE] = record['state_node_ids'][starts, -1].double()
        accumulator[starts, START_POSE:START_POSE+4] = record['state_pose'][starts]
        accumulator[starts, COMPLETE_PREFIX] = 1.
    # A legacy resume without a diagnostic prefix must not masquerade as a full return.
    accumulator[:, DISCOUNTED] += accumulator[:, WEIGHT]*rewards
    accumulator[:, WEIGHT] *= gamma
    accumulator[:, PATH] += record['path_increment']
    accumulator[:, BLOCKED] += hit
    rows = torch.arange(len(actions))
    accumulator[rows, 6+actions] += 1.
    accumulator[rows, 11+actions] += rewards
    for name, column in _component_columns(record).items():
        accumulator[:, column] += record['reward_'+name]
    if 'reward_base' in record:
        turning = (actions == 2) | (actions == 3)
        correct = ((record['distance_before'] <= 1.) & (record['heading_before'] > 25.)
                   & (record['heading_after'] < record['heading_before']))
        accumulator[:, NEAR_CORRECTING_TURNS] += turning & correct
    accumulator[:, RECORDED_STEPS] += 1.


def episode_diagnostic_record(accumulator, lane, record, start_value, terminated, next_value):
    a = accumulator[lane]
    complete_prefix = bool(a[COMPLETE_PREFIX])
    complete_return = complete_prefix and bool(terminated)
    actual = float(a[DISCOUNTED])
    bootstrap = 0. if bool(terminated) else float(a[WEIGHT])*float(next_value)
    error = float(start_value)-actual
    result = dict(discounted_return=actual if complete_prefix else None,
                discounted_return_is_complete=complete_return,
                diagnostic_prefix_complete=complete_prefix,
                discounted_return_with_bootstrap=actual+bootstrap if complete_prefix else None,
                start_value_minus_discounted_return=error if complete_return else None,
                start_value_absolute_error=abs(error) if complete_return else None,
                start_value_minus_bootstrapped_return=(float(start_value)-actual-bootstrap
                                                      if complete_prefix else None),
                timeout_bootstrap=bootstrap,
                start_node_id=int(a[START_NODE]) if complete_prefix else None,
                end_node_id=int(record['next_state_node_ids'][lane, -1]),
                start_pose=[_finite(v) for v in a[START_POSE:START_POSE+4]],
                end_pose=[_finite(v) for v in record['next_pose'][lane]],
                start_distance_m=_finite(a[START_DISTANCE]),
                end_distance_m=_finite(record['distance_after'][lane]),
                start_heading_error_deg=_finite(a[START_HEADING]),
                end_heading_error_deg=_finite(record['heading_after'][lane]),
                path_length_m=_finite(a[PATH]),
                action_counts=[int(v) for v in a[6:11]],
                invalid_move_count=int(a[BLOCKED]),
                action_reward_sums=[float(v) for v in a[11:16]],
                reward_components={name: _finite(a[column]) for name, column in _component_columns(record).items()},
                diagnostic_recorded_steps=int(a[RECORDED_STEPS]))
    if 'reward_base' in record:
        result['near_correcting_turns'] = int(a[NEAR_CORRECTING_TURNS]) if complete_prefix else None
    return result


def summarize_diagnostics(data, episodes, goal_count):
    complete = [e for e in episodes if e['discounted_return_is_complete']]
    successes = [e for e in episodes if e['success']]
    def average(values):
        known = [float(v) for v in values if v is not None and math.isfinite(float(v))]
        return sum(known)/len(known) if known else None
    goals = data['goal_index'].flatten()
    return dict(completed_discounted_return_mae=average(e['start_value_absolute_error'] for e in complete),
                completed_discounted_return_bias=average(e['start_value_minus_discounted_return'] for e in complete),
                completed_discounted_return_count=len(complete),
                success_start_distance_mean=average(e['start_distance_m'] for e in successes),
                success_path_length_mean=average(e['path_length_m'] for e in successes),
                success_episode_length_mean=average(e['length'] for e in successes),
                goal_transition_counts=torch.bincount(goals, minlength=goal_count).tolist(),
                goal_success_counts=[sum(e['success'] and e['goal_index'] == g for e in episodes)
                                     for g in range(goal_count)],
                goal_completed_counts=[sum(e['goal_index'] == g for e in episodes) for g in range(goal_count)],
                reward_component_means={name: average(data['reward_'+name].flatten().tolist())
                                        for name in _component_columns(data)})


def pack_rollout_cpu(rollout):
    """Independent CPU trajectory record with one frozen feature vector per node.

    No raw images. All original training targets, latent noise and behavior
    probabilities survive unchanged; reconstruction is by the node-ID histories.
    """
    data = rollout.tensors
    sources = [('state_node_ids', 'state'), ('next_state_node_ids', 'next_state'),
               ('goal_node_id', 'goal')]
    if any(ids not in data or features not in data for ids, features in sources):
        raise ValueError('record_diagnostics must be enabled to pack a rollout')
    node_parts = [_cpu(data[ids]).flatten() for ids, _ in sources]
    all_nodes = torch.cat(node_parts)
    nodes, inverse = torch.unique(all_nodes, sorted=True, return_inverse=True)
    first = torch.full((len(nodes),), len(all_nodes), dtype=torch.long)
    first.scatter_reduce_(0, inverse, torch.arange(len(all_nodes)), reduce='amin', include_self=True)
    features = torch.empty((len(nodes), data['state'].shape[-1]), dtype=data['state'].dtype)
    offset = 0
    for (_, name), ids in zip(sources, node_parts):
        source = data[name][:, 0] if name == 'goal' else data[name].flatten(0, 1)
        selected = (first >= offset) & (first < offset+len(ids))
        indexes = (first[selected]-offset).to(device=source.device)
        features[selected] = source.index_select(0, indexes).detach().cpu()
        offset += len(ids)
    feature_rows = {}
    offset = 0
    for (_, name), ids in zip(sources, node_parts):
        source = data[name][:, 0] if name == 'goal' else data[name].flatten(0, 1)
        rows = inverse[offset:offset+len(ids)]
        # Batch copies keep peak CPU/GPU scratch bounded; equality checks the
        # exact values that were consumed, not merely a promise about cache size.
        for begin in range(0, len(rows), 1024):
            end = min(begin+1024, len(rows))
            observed = source[begin:end].detach().cpu()
            expected = features.index_select(0, rows[begin:end])
            if not torch.equal(observed, expected):
                raise ValueError('A node has inconsistent frozen features within one rollout')
            if name == 'goal':
                history = data['goal'][begin:end].detach().cpu()
                if not torch.equal(history, expected[:, None, :].expand_as(history)):
                    raise ValueError('Goal history is not a repeated immutable frozen feature')
        row_shape = data['goal_node_id'].shape if name == 'goal' else data[name].shape[:-1]
        key = 'goal_feature_row_id' if name == 'goal' else name+'_feature_row_ids'
        feature_rows[key] = rows.reshape(row_shape).clone()
        offset += len(ids)
    transitions = {key: _cpu(value) for key, value in data.items()
                   if key not in {'state', 'goal', 'next_state'}}
    transitions.update(feature_rows)
    return dict(schema_version=1, node_ids=nodes, node_features=features,
                transitions=transitions, policy_fingerprint=rollout.policy_fingerprint,
                round_metrics=dict(rollout.metrics),
                feature_semantics='one immutable frozen ResNet vector per node; goal vector repeated over four frames')
