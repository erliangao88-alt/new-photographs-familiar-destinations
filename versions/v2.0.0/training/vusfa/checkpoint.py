"""Committed training snapshots, including ongoing logical navigation episodes.

Snapshots contain only CPU tensors and ordinary Python values and are loadable
with ``torch.load(..., weights_only=True)``. Save synchronously at an update
boundary. A partially applied optimizer update must never be labelled committed.
"""
from collections import OrderedDict
import copy
import hashlib
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch


SNAPSHOT_VERSION = 1
_LANE_FIELDS = (
    'pose_indices', 'goal_indices', 'episode_seeds', 'steps', 'active',
    'last_success', 'start_from_far_pool', 'allowed', 'history_pose_indices',
)
_COLLECTOR_FIELDS = (
    'episode_returns', 'episode_start_values', 'episode_diagnostics',
)
_ROOM_SETTINGS = (
    'scene', 'lanes', 'seed', 'max_steps', 'history_frames', 'mask_enabled',
    'success_reward', 'step_reward', 'task_mode',
)


def cpu_snapshot(value):
    """Detach/copy recursively; never retain aliases to live training tensors."""
    if isinstance(value, torch.Tensor):
        return value.detach().to('cpu', copy=True)
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(item) for item in value)
    if isinstance(value, list):
        return [cpu_snapshot(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f'Unsupported checkpoint value: {type(value).__name__}')


def _room_identity(room):
    identity = {key: getattr(room, key) for key in _ROOM_SETTINGS if hasattr(room, key)}
    if getattr(room, 'reward_version', None) is not None:
        identity['reward_version'] = room.reward_version
    if getattr(room, '_lane_goals', None) is not None:
        identity['goal_allocation'] = room.goal_allocation
        identity['lane_goals'] = room._lane_goals.tolist()
    identity['goals'] = room._goals.tolist()
    identity['anchors_sha256'] = hashlib.sha256(np.asarray(room._anchors).tobytes()).hexdigest()
    return identity


def _rng_snapshot():
    name, keys, position, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(),
                numpy=(name, torch.from_numpy(keys.astype(np.int64)), position, gaussian, cached),
                torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=([state.cpu().clone() for state in torch.cuda.get_rng_state_all()]
                            if torch.cuda.is_initialized() else []))


def _restore_rng(state):
    random.setstate(state['python'])
    name, keys, position, gaussian, cached = state['numpy']
    np.random.set_state((name, keys.cpu().numpy().astype(np.uint32), position, gaussian, cached))
    torch.set_rng_state(state['torch_cpu'].cpu())
    if state['torch_cuda']:
        if not torch.cuda.is_available() or len(state['torch_cuda']) != torch.cuda.device_count():
            raise ValueError('Checkpoint CUDA RNG device count differs from this host')
        torch.cuda.set_rng_state_all([value.cpu() for value in state['torch_cuda']])


def _collector_snapshot(collector):
    room = collector.room
    protected = set(room.history_pose_indices.detach().cpu().reshape(-1).tolist())
    protected.update(room.pose_indices.detach().cpu().tolist())
    if any(node < 0 for node in protected):
        raise ValueError('Cannot checkpoint uninitialized navigation lanes')
    dynamic = {node for node in protected if node >= len(room._anchors)}
    cells = {node // 24 for node in dynamic}
    if not dynamic.issubset(room._pictures) or not cells.issubset(room._cells):
        raise ValueError('Ongoing trajectory is missing a native pose or camera frame')
    nodes_with_features = protected | set(room._goals.tolist())
    feature_cache = collector.features.cache
    # Keep the actual feature values already used by live histories and goals.
    # Cold entries and unrelated cached views are intentionally not serialized.
    features = [(int(node), cpu_snapshot(feature)) for node, feature in feature_cache.items()
                if node in nodes_with_features]
    valid_node = lambda node: node < len(room._anchors) or node in dynamic
    state = dict(
        identity=_room_identity(room),
        distance_field_sha256=getattr(room, 'distance_field_sha256', None),
        lanes={name: cpu_snapshot(getattr(room, name)) for name in _LANE_FIELDS if hasattr(room, name)},
        ordinals=cpu_snapshot(room._ordinals), next_cell=int(room._next_cell),
        # Coordinates/IDs are tiny compared with RGB. Retain the complete live
        # mapping, even though unrelated native images are discarded on resume.
        cells={cell: cpu_snapshot(value) for cell, value in room._cells.items()},
        pictures=[(int(node), cpu_snapshot(frame)) for node, frame in room._pictures.items()
                  if node in dynamic],
        edges={tuple(map(int, pair)): int(target) for pair, target in room._edges.items()
               if valid_node(pair[0]) and valid_node(target)},
        distances={tuple(map(int, pair)): float(value) for pair, value in room._distances.items()
                   if pair[0] in cells},
        base_distances={tuple(map(int, pair)): float(value)
                        for pair, value in room._base_distances.items()},
        round_number=int(collector.round_number),
        accumulators={name: cpu_snapshot(getattr(collector, name)) for name in _COLLECTOR_FIELDS
                      if hasattr(collector, name)},
        feature_cache=features,
        cache_scope='existing current/history/goal features; only live-history dynamic RGB',
        feature_keys_missing=sorted(nodes_with_features.difference(feature_cache)),
    )
    if hasattr(room, 'journal_hashes'):
        state['journal_hashes'] = {node: value for node, value in room.journal_hashes.items()
                                   if valid_node(node)}
    return state


def _check_curriculum_lanes(curriculum, round_number, goal_indices):
    if curriculum.completed_rounds != round_number:
        raise ValueError('Curriculum and checkpoint rounds disagree')
    lane_goals = set(goal_indices.detach().cpu().unique().tolist())
    if not lane_goals.issubset(curriculum.active_goal_indices):
        raise ValueError('Checkpoint contains lanes assigned an inactive curriculum goal')


def build_checkpoint(model, learner, config, collector, round_number, steps, *, log_offsets=None):
    """Build an independent CPU snapshot after a complete update (or at round 0)."""
    if type(round_number) is not int or type(steps) is not int or min(round_number, steps) < 0:
        raise ValueError('Invalid committed round/step counters')
    if collector.round_number != round_number or learner.completed_environment_steps != steps:
        raise ValueError('Collector/learner clocks do not describe a completed update')
    if 'lanes' in config and 'rollout_steps' in config:
        if steps != round_number * config['lanes'] * config['rollout_steps']:
            raise ValueError('Round and environment-step clocks disagree')
    offsets = {} if log_offsets is None else dict(log_offsets)
    if any(type(value) is not int or value < 0 for value in offsets.values()):
        raise ValueError('Log offsets must be nonnegative byte counts')
    payload = dict(snapshot_version=SNAPSHOT_VERSION, committed=True,
                model_name='VUSFA-PPO', architecture_version=1,
                objective_version=learner.objective_version,
                model=cpu_snapshot(model.state_dict()), learner=cpu_snapshot(learner.state_dict()),
                config=copy.deepcopy(dict(config)), round=round_number, environment_steps=steps,
                collector=_collector_snapshot(collector), rng=_rng_snapshot(), log_offsets=offsets)
    if config.get('goal_curriculum') is not None:
        curriculum = collector.goal_curriculum
        _check_curriculum_lanes(curriculum, round_number, collector.room.goal_indices)
        payload['goal_curriculum'] = cpu_snapshot(curriculum.state_dict())
    if 'sf_target_tau' in config:
        teacher = collector.sf_teacher
        if int(teacher.updates.item()) != round_number:
            raise ValueError('SF target update count differs from committed round')
        payload['sf_teacher'] = cpu_snapshot(teacher.state_dict())
    return payload


def atomic_save(path, payload, retain_previous=True):
    """Write/flush first, then replace. A failed save cannot destroy latest.pt.

    ``previous.pt`` is a separately committed copy of the preceding latest.pt.
    Temporary files are local to the destination directory for atomic rename.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = previous_temporary = None
    try:
        fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
        temporary = Path(name)
        with os.fdopen(fd, 'wb') as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if retain_previous and path.exists():
            fd, name = tempfile.mkstemp(prefix='previous.', suffix='.tmp', dir=path.parent)
            previous_temporary = Path(name)
            with path.open('rb') as source, os.fdopen(fd, 'wb') as destination:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
                destination.flush()
                os.fsync(destination.fileno())
            os.replace(previous_temporary, path.with_name('previous.pt'))
            previous_temporary = None
        os.replace(temporary, path)
        temporary = None
    finally:
        for pending in (temporary, previous_temporary):
            if pending is not None:
                try:
                    pending.unlink(missing_ok=True)
                except OSError:
                    pass  # Never conceal the serialization/IO exception.


def restore_checkpoint(payload, model, learner, collector, *, expected_config=None):
    """Restore a committed snapshot into newly constructed model/room/collector.

    Native renderer and irrelevant caches start lazily. Current images/features,
    episode identities, reset sequence, learning clocks and RNGs are preserved;
    bitwise equivalence of future fresh native renders across hosts is not promised.
    """
    from .env.fine_env import _xyz_key

    if payload.get('snapshot_version') != SNAPSHOT_VERSION or payload.get('committed') is not True:
        raise ValueError('Not a supported, fully committed training snapshot')
    if expected_config is not None and payload['config'] != dict(expected_config):
        raise ValueError('Checkpoint configuration differs from requested configuration')
    if payload.get('architecture_version') != 1:
        raise ValueError('Checkpoint architecture differs from rollback VUSFA')
    if payload['objective_version'] != learner.objective_version:
        raise ValueError('Checkpoint objective differs from current learner')
    if payload['learner']['total_environment_steps'] != learner.total_environment_steps:
        raise ValueError('Checkpoint environment budget differs from requested budget')
    room = collector.room
    state = payload['collector']
    if state['identity'] != _room_identity(room):
        raise ValueError('Checkpoint room, reward, goals or lane settings differ')
    if (state['round_number'] != payload['round'] or
            payload['learner']['completed_environment_steps'] != payload['environment_steps']):
        raise ValueError('Checkpoint learning clocks disagree')
    if payload['config'].get('goal_curriculum') is not None:
        curriculum_state = payload.get('goal_curriculum')
        if not isinstance(curriculum_state, dict):
            raise ValueError('Checkpoint missing curriculum stage and promotion history')
        curriculum = collector.goal_curriculum
        curriculum.load_state_dict(curriculum_state)
        _check_curriculum_lanes(curriculum, payload['round'], state['lanes']['goal_indices'])
        room.set_active_goals(curriculum.active_goal_indices)
    if 'sf_target_tau' in payload['config']:
        teacher_state = payload.get('sf_teacher')
        if teacher_state is None or int(teacher_state['updates'].item()) != payload['round']:
            raise ValueError('Checkpoint SF target state missing or inconsistent with round')
        collector.sf_teacher.load_state_dict(teacher_state, strict=True)
    if payload['rng']['torch_cuda'] and (
            not torch.cuda.is_available() or len(payload['rng']['torch_cuda']) != torch.cuda.device_count()):
        raise ValueError('Checkpoint CUDA RNG device count differs from this host')
    model_state = model.state_dict()
    if model_state.keys() != payload['model'].keys() or any(
            model_state[name].shape != value.shape for name, value in payload['model'].items()):
        raise ValueError('Checkpoint model parameters differ from current model')
    for name, value in state['lanes'].items():
        if not hasattr(room, name) or getattr(room, name).shape != value.shape:
            raise ValueError(f'Checkpoint lane field differs: {name}')
    for name, value in state['accumulators'].items():
        if not hasattr(collector, name) or getattr(collector, name).shape != value.shape:
            raise ValueError(f'Checkpoint collector field differs: {name}')
    if state['ordinals'].shape != (room.lanes,):
        raise ValueError('Checkpoint reset sequence differs')
    model.load_state_dict(payload['model'], strict=True)
    learner.load_state_dict(payload['learner'])
    for name, value in state['lanes'].items():
        getattr(room, name).copy_(value.to(device=room.device))
    room._ordinals = state['ordinals'].cpu().numpy().copy()
    room._next_cell = state['next_cell']
    room._cells = {cell: value.cpu().numpy().copy() for cell, value in state['cells'].items()}
    room._keys = {_xyz_key(value): cell for cell, value in room._cells.items()}
    room._pictures = OrderedDict((node, value.cpu().numpy().copy()) for node, value in state['pictures'])
    room._edges = copy.deepcopy(state['edges'])
    if state.get('distance_field_sha256') == getattr(room, 'distance_field_sha256', None):
        room._distances = copy.deepcopy(state['distances'])
        room._base_distances = copy.deepcopy(state['base_distances'])
    else:
        # The new room already loaded the qualified anchor distances. Compute
        # off-grid values from the current field when a trajectory needs them.
        room._distances.clear()
    if 'journal_hashes' in state:
        room.journal_hashes = copy.deepcopy(state['journal_hashes'])
    elif hasattr(room, 'journal_hashes'):
        room.journal_hashes.clear()
    for name, value in state['accumulators'].items():
        getattr(collector, name).copy_(value.to(device=room.device))
    collector.round_number = state['round_number']
    collector.features.cache = OrderedDict((node, value.to(room.device, copy=True))
                                           for node, value in state['feature_cache'])
    _restore_rng(payload['rng'])  # Construction/load operations must not consume resumed RNG.
    return dict(round=payload['round'], environment_steps=payload['environment_steps'],
                log_offsets=copy.deepcopy(payload['log_offsets']))
