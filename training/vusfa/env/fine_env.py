"""Native 15-degree LoCoBot sampling. Grid anchors are for reset only.

Off-grid movement uses native collision checks and real camera frames. Each wave
keeps its frames immutable until the learner has replayed every trajectory.
"""
from collections import OrderedDict
import json
from pathlib import Path
import random

import numpy as np
import torch

from .lane_api import LaneAPI, _bounds, _host_indices
from .paths import ANCHOR_ROOT


N_HEADINGS = 24
ANGLE = 15
STEP = .25
POSITION_EPS = .001
YAW_EPS = 1.
POTENTIAL_REWARD_VERSION = 'fixed_goal_potential_v1'
POTENTIAL_DISCOUNT = .99


def _xyz_key(xyz):
    # Only merge float32 pose roundoff (10 micrometres), never round movement to a cell.
    return tuple(round(float(v), 5) for v in xyz)


def _angle_delta(a, b):
    return (a - b + 180.) % 360. - 180.


def _stop_region(walking_distance, heading_error):
    near = walking_distance <= 1.
    return near, near & (heading_error <= 25.)


def navigation_potential(distance, heading_error):
    """Bounded progress of a live pose, using native walking distance in metres."""
    remaining_turns = np.clip(np.ceil(np.maximum(np.abs(heading_error)-25., 0.)/ANGLE), 0., 11.)
    proximity = .3*np.exp(-np.maximum(distance-1., 0.)/1.5)
    heading_weight = np.clip(2.-distance, 0., 1.)
    return proximity + .6*heading_weight*(1.-remaining_turns/11.)


def potential_reward_components(distance, heading, next_distance, next_heading, stop, *, gamma=POTENTIAL_DISCOUNT):
    """True STOP has an absorbing successor; a time limit retains its final pose."""
    near, eligible = _stop_region(next_distance, next_heading)
    base = np.where(stop, np.where(eligible, 9.99, np.where(near, .99, -1.)), -.01)
    current = navigation_potential(distance, heading)
    successor = np.where(stop, 0., navigation_potential(next_distance, next_heading))
    return base, gamma*successor-current, current, successor


class _PoseTable:
    """Indexable by CPU/GPU tensors; gather just the requested room observations."""
    def __init__(self, room, rgb):
        self.room = room
        self.rgb = rgb

    def __getitem__(self, indices):
        if isinstance(indices, tuple):
            index, columns = indices
            return self[index][..., columns]
        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().numpy()
        indices = np.asarray(indices)
        flat = indices.reshape(-1)
        if self.rgb:
            result = self.room._frames_at(flat)
        else:
            result = self.room._poses_at(flat)
        array = result.reshape((*indices.shape, *result.shape[1:]))
        return torch.as_tensor(array, device=self.room.device)


class FineRoom(LaneAPI):
    """Stable anchor IDs are (old_cell * 24 + yaw_bin). Dynamic IDs stay valid per wave."""
    def __init__(self, path, *, device, lanes=32, seed=351, max_steps=512, history_frames=4,
                 mask_enabled=True, pixel_tolerance=0., success_reward=10., step_reward=-.01,
                 far_start_probability=0., far_start_fraction=.1, far_start_min_cells=16,
                 task_mode='guide_stop', goal_pose_indices=None, anchor_dir=None, service=None,
                 reward_version=None, gamma=POTENTIAL_DISCOUNT,
                 goal_allocation='uniform_per_episode'):
        if task_mode != 'guide_stop' or far_start_probability or pixel_tolerance:
            raise ValueError('FineRoom uses the guide STOP task with uniform starts and native pose masks.')
        for name, count in [('lanes', lanes), ('max_steps', max_steps), ('history_frames', history_frames)]:
            if type(count) is not int or count < 1:
                raise ValueError(f'{name} must be a positive integer')
        if type(seed) is not int or seed < 0:
            raise ValueError('Invalid seed')
        if reward_version not in (None, POTENTIAL_REWARD_VERSION):
            raise ValueError(f'Unknown reward_version: {reward_version}')
        if reward_version is not None and (step_reward != -.01 or success_reward != 10.):
            raise ValueError('Potential reward protocol requires its fixed base rewards')
        if type(gamma) not in (int, float) or not 0 < gamma <= 1:
            raise ValueError('Reward discount must be in (0, 1]')
        self.gamma = gamma
        self.reward_version = reward_version
        path = Path(path)
        self.scene = path.stem
        self.device, self.lanes, self.seed = torch.device(device), lanes, seed
        self.max_steps, self.history_frames = max_steps, history_frames
        self.num_actions, self.task_mode = 5, task_mode
        self.mask_enabled, self.success_reward, self.step_reward = mask_enabled, success_reward, step_reward
        self.far_start_probability = 0.
        folder = Path(anchor_dir) if anchor_dir is not None else ANCHOR_ROOT
        self._anchors = np.load(folder / (self.scene + '.poses.npy'), mmap_mode='r', allow_pickle=False)
        self._images = np.load(folder / (self.scene + '.rgb.npy'), mmap_mode='r', allow_pickle=False)
        meta = json.loads((folder / (self.scene + '.json')).read_bytes())
        with np.load(path, allow_pickle=False) as data:
            original = data['poses']
            self._legacy_moves = data['transitions']
            old_goals = data['goal_pose_indices']
        n = len(self._anchors)
        if (self._anchors.shape != (len(original)*6, 4) or self._images.shape != (n,224,224,3)
                or self._images.dtype != np.uint8 or not np.isfinite(self._anchors).all()
                or not np.allclose(self._anchors[::6], original, atol=.001, rtol=0)
                or not np.allclose(self._anchors.reshape(-1,24,4)[:,:,:3],
                                   self._anchors[::24,None,:3], atol=.001, rtol=0)
                or not np.allclose(_angle_delta(self._anchors[:,3].reshape(-1,24), np.arange(24)*15),
                                   0., atol=.02, rtol=0)):
            raise ValueError(f'{self.scene}: invalid native fine-heading anchors')
        fixed_goals = _host_indices(meta['goal_pose_indices'], 'native goals')
        if not np.array_equal(fixed_goals, old_goals//4*24 + old_goals%4*6):
            raise ValueError(f'{self.scene}: native goals differ from the trained catalog')
        goals = fixed_goals if goal_pose_indices is None else _host_indices(goal_pose_indices,'goal_pose_indices')
        _bounds(goals, n, 'goals')
        if not len(goals) or len(np.unique(goals)) != len(goals):
            raise ValueError('Expected distinct goals')
        self.goal_pose_indices = torch.as_tensor(goals.copy(), device=self.device)
        self._goals = goals
        self._reset_goal_indices = np.arange(len(goals), dtype=np.int64)
        if goal_allocation not in ('uniform_per_episode', 'fixed_balanced_lanes'):
            raise ValueError(f'Unknown goal_allocation: {goal_allocation}')
        self.goal_allocation = goal_allocation
        self._lane_goals = None
        if goal_allocation == 'fixed_balanced_lanes':
            # A dedicated seed stream keeps task allocation independent of all
            # episode start and yaw draws, including after restoring a run.
            assignment_rng = np.random.default_rng(np.random.SeedSequence([seed, 78241]))
            goal_order = assignment_rng.permutation(len(goals))
            self._lane_goals = assignment_rng.permutation(goal_order[np.arange(lanes) % len(goals)])
        self._n_base = n//24
        self._next_cell = self._n_base
        self._base_keys = {_xyz_key(p[:3]):i for i,p in enumerate(self._anchors[::24])}
        self._cells, self._keys = {}, {}
        self._pictures = OrderedDict()
        self._edges, self._distances = {}, {}
        self._base_distances = {}
        self.distance_field_sha256 = None
        field_path = folder / (self.scene + '.distances.npz')
        if not field_path.is_file() and service is None:
            raise FileNotFoundError(f'Missing qualified 15-degree walking-distance field: {field_path}')
        if field_path.is_file():
            from .protocol import sha256
            with np.load(field_path, allow_pickle=False) as field:
                meters = field['distances_m']
                if ('schema' not in field or int(field['schema'].item()) != 2
                        or meters.shape != (self._n_base, len(fixed_goals))
                        or not np.array_equal(field['goal_pose_indices'], fixed_goals)
                        or str(field['poses_sha256'].item()) != meta['pose_sha256']
                        or str(field['field_sha256'].item()) != sha256(folder / (self.scene + '.field.npz'))
                        or str(field['survey_sha256'].item()) != sha256(folder / (self.scene + '.survey.npz'))
                        or not np.isfinite(meters).all() or np.any(meters < 0)):
                    raise ValueError('Unqualified native anchor distance field')
                self.distance_field_sha256 = str(field['field_sha256'].item())
                columns = {int(g):i for i,g in enumerate(fixed_goals)}
                for j,g in enumerate(goals):
                    if int(g) in columns:
                        self._base_distances.update(((i,j),float(v)) for i,v in enumerate(meters[:, columns[int(g)]]))
        self._service = service
        self._owns_service = service is None
        self.rgb, self.poses = _PoseTable(self,True), _PoseTable(self,False)
        bases = sorted(range(self._n_base), key=lambda k: tuple(self._anchors[k*24,[0,2,1]]))
        self._eligible = []
        for goal in goals:
            allowed = np.linalg.norm(self._anchors[::24, [0,2]] - self._anchors[goal, [0,2]],axis=1) > .125
            self._eligible.append([k for k in bases if allowed[k]])
        self._ordinals = np.zeros(lanes,dtype=np.int64)
        self._all = torch.arange(lanes,device=self.device)
        self.pose_indices = torch.full((lanes,), -1, device=self.device,dtype=torch.long)
        self.goal_indices = torch.zeros_like(self.pose_indices)
        self.episode_seeds = torch.zeros_like(self.pose_indices)
        self.steps = torch.zeros_like(self.pose_indices)
        self.active = torch.zeros(lanes, device=self.device,dtype=torch.bool)
        self.last_success = torch.zeros_like(self.active)
        self.start_from_far_pool = torch.zeros_like(self.active)
        self.allowed = torch.ones((lanes,5),device=self.device,dtype=torch.bool)
        self.history_pose_indices = torch.full((lanes,history_frames),-1,device=self.device,dtype=torch.long)
        self.far_start_thresholds_m = (None,) * len(goals)
        self.far_start_pool_sizes = (0,) * len(goals)

    @property
    def service(self):
        if self._service is None:
            from .fine_native import NativeFineService
            self._service = NativeFineService(self.scene)
        return self._service

    def scene_lease(self):
        return self.service.scene_lease()

    def close(self):
        if self._service is not None and self._owns_service:
            self._service.close()
        self._service = None
        self._images._mmap.close()
        self._anchors._mmap.close()

    def _poses_at(self, nodes):
        nodes = np.asarray(nodes, np.int64)
        if np.any(nodes < 0):
            raise ValueError('Uninitialized fine pose')
        base = nodes < len(self._anchors)
        result = np.empty((len(nodes),4),np.float32)
        result[base] = self._anchors[nodes[base]]
        for i in np.flatnonzero(~base):
            cell, heading = divmod(int(nodes[i]),24)
            result[i, :3], result[i, 3] = self._cells[cell], 15*heading
        return result

    def _frames_at(self, nodes):
        nodes = np.asarray(nodes,np.int64)
        if np.any(nodes < 0):
            raise ValueError('Uninitialized fine camera')
        base = nodes < len(self._anchors)
        result = np.empty((len(nodes),224,224,3),np.uint8)
        result[base] = self._images[nodes[base]]
        for i in np.flatnonzero(~base):
            result[i] = self._pictures[int(nodes[i])]
        return result

    def _register(self, pose):
        xyz = _xyz_key(pose[:3])
        cell = self._base_keys.get(xyz)
        if cell is None:
            cell = self._keys.get(xyz)
            if cell is None:
                cell = self._next_cell
                self._next_cell += 1
                self._keys[xyz] = cell
                self._cells[cell] = np.array(pose[:3],np.float32)
        heading = int(round(float(pose[3])/15)) % 24
        if abs(_angle_delta(float(pose[3]),heading*15)) > .02:
            raise ValueError(f'Native heading outside 15-degree bins: {pose}')
        return cell*24 + heading

    def begin_wave(self):
        """The previous wave is fully committed. Keep every active history plus a small warm cache."""
        protected = set(self.history_pose_indices[self.active].flatten().cpu().tolist())
        warm = set(list(self._pictures)[-max(256, self.lanes):])
        keep = protected | warm
        for node in list(self._pictures):
            if node not in keep:
                del self._pictures[node]
        cells = {node//24 for node in keep if node >= len(self._anchors)}
        for cell in list(self._cells):
            if cell not in cells:
                xyz = self._cells.pop(cell)
                del self._keys[_xyz_key(xyz)]
        self._distances = {k:v for k,v in self._distances.items() if k[0] in cells}
        self._edges = {k:v for k,v in self._edges.items()
                       if (k[0]<len(self._anchors) or k[0] in keep)
                       and (v<len(self._anchors) or v in self._pictures)}
        if hasattr(self,'journal_hashes'):
            for key in list(self.journal_hashes):
                if key >= len(self._anchors) and key not in keep:
                    del self.journal_hashes[key]

    def set_active_goals(self, goal_indices):
        """Select global goal indices for future resets; ongoing lanes keep their tasks."""
        selected = _host_indices(goal_indices, 'active goal indices')
        _bounds(selected, len(self._goals), 'active goal indices')
        if not len(selected) or len(np.unique(selected)) != len(selected):
            raise ValueError('Expected a nonempty set of distinct active goal indices')
        if self._lane_goals is not None and len(selected) != len(self._goals):
            raise ValueError('Fixed balanced lanes require all goals to be active')
        self._reset_goal_indices = selected.copy()

    def reset(self, lanes=None, *, start_indices=None, goal_indices=None, seeds=None, render=True):
        idx = self._lane_indices(lanes)
        ids = idx.cpu().numpy()
        def overrides(raw, maximum, name):
            if raw is None:
                return None
            result = _host_indices(raw,name)
            if len(result) != len(ids):
                raise ValueError(f'{name} must have one value per lane')
            _bounds(result, maximum, name)
            return result
        starts = overrides(start_indices,len(self._anchors),'start_indices')
        goals = overrides(goal_indices,len(self._goals),'goal_indices')
        keys = overrides(seeds,2**32,'seeds')
        if keys is None:
            keys = np.array([np.random.SeedSequence([self.seed,int(i),int(self._ordinals[i])])
                             .generate_state(1)[0] for i in ids],np.int64)
        if goals is None and self._lane_goals is not None:
            goals = self._lane_goals[ids]
        elif goals is None:
            pool = self._reset_goal_indices
            picks = [np.random.default_rng(int(k)).integers(len(pool)) for k in keys]
            goals = pool[np.asarray(picks, dtype=np.int64)]
        elif not np.isin(goals, self._reset_goal_indices).all():
            raise ValueError('Requested reset goal is outside the active curriculum stage')
        if starts is None:
            starts = np.empty(len(ids),np.int64)
            for j,(k,g) in enumerate(zip(keys,goals)):
                rng = random.Random(int(np.random.default_rng(int(k)).integers(0,2**32)))
                starts[j] = 24*rng.choice(self._eligible[g]) + rng.randrange(24)
        if np.any(np.linalg.norm(self._anchors[starts][:,[0,2]]-
                                 self._anchors[self._goals[goals]][:,[0,2]],axis=1) <= .125):
            raise ValueError('Initial location is inside the excluded goal cell')
        self.goal_indices[idx] = torch.as_tensor(goals,device=self.device)
        pos = torch.as_tensor(starts,device=self.device)
        self.pose_indices[idx] = pos
        self.history_pose_indices[idx] = pos[:,None]
        self.episode_seeds[idx] = torch.as_tensor(keys,device=self.device)
        self.steps[idx] = 0
        self.active[idx], self.last_success[idx], self.allowed[idx] = True, False, True
        self._ordinals[ids] += 1
        if render:
            return self.observe(idx)

    def _center_distance(self, nodes, goals, *, transition=None, phase='lookup'):
        pairs = [(int(n)//24,int(g)) for n,g in zip(nodes,goals)]
        def cache(cell):
            return self._base_distances if cell < self._n_base else self._distances
        missing = sorted({p for p in pairs if p not in cache(p[0])})
        if missing:
            start = self._poses_at([cell*24 for cell,_ in missing])
            target = self._anchors[[self._goals[g] for _,g in missing]]
            try:
                values = np.asarray(self.service.distances_many(start,target),dtype=np.float64)
            except ValueError as exc:
                context = getattr(exc, 'distance_context', None)
                if context is not None and 'query_index' in context:
                    q = context['query_index']
                    cell, goal = missing[q]
                    context.update(scene=self.scene,phase=phase,cell=cell,goal_index=goal,
                                   goal_pose=target[q].tolist(),field_sha256=self.distance_field_sha256)
                    if transition is not None:
                        lanes,actions,before,after=transition
                        matched=[i for i,pair in enumerate(pairs) if pair == (cell,goal)]
                        i=matched[0]
                        context.update(lane=int(lanes[i]),matched_lanes=len(matched),action=int(actions[i]),
                                       action_name=('forward','backward','left','right','stop')[int(actions[i])],
                                       before_id=int(before[i]), after_id=int(after[i]),
                                       before_pose=self._poses_at([before[i]])[0].tolist(),
                                       after_pose=self._poses_at([after[i]])[0].tolist())
                raise
            if values.shape != (len(missing),) or np.any(~np.isfinite(values)) or np.any(values < 0):
                raise ValueError('Incomplete native walking-distance field')
            for pair, value in zip(missing,values):
                cache(pair[0])[pair] = value
        return np.array([cache(p[0])[p] for p in pairs])

    def route_metrics(self, start_pose_ids, goal_indices):
        nodes = _host_indices(start_pose_ids,'starts')
        goals = _host_indices(goal_indices,'goals')
        distances = self._center_distance(nodes,goals)
        return [dict(goal_walk_m=float(d),shortest_walk_m=max(0.,float(d)-1.)) for d in distances]

    def stop_status_now(self, lanes=None):
        """Training labels at the current pose: successful STOP, near but misaligned."""
        idx = self._lane_indices(lanes)
        nodes, goals, active = torch.stack(
            (self.pose_indices[idx], self.goal_indices[idx], self.active[idx])
        ).cpu().numpy()
        if not active.all():
            raise RuntimeError('Reset inactive lanes before checking STOP eligibility')
        distance = self._center_distance(nodes, goals)
        goal_yaw = self._anchors[self._goals[goals], 3]
        error = np.abs(_angle_delta(nodes % N_HEADINGS * ANGLE, goal_yaw))
        near, eligible = _stop_region(distance, error)
        return (torch.as_tensor(eligible, device=self.device),
                torch.as_tensor(near & ~eligible, device=self.device))

    def step(self, actions, lanes=None):
        idx = self._lane_indices(lanes)
        a = _host_indices(actions,'actions')
        if len(a) != len(idx):
            raise ValueError('Expected one action per selected lane')
        _bounds(a,5,'actions')
        if not self.active[idx].all():
            raise RuntimeError('Reset inactive lanes before stepping')
        before = self.pose_indices[idx].cpu().numpy()
        goals = self.goal_indices[idx].cpu().numpy()
        after = before.copy()
        for action,delta in ((2,-1),(3,1)):
            which = a==action
            after[which] = before[which]//24*24 + (before[which]%24+delta)%24
        # Already exhaustively qualified native cardinal transitions can be reused exactly.
        moving = a < 2
        cardinal = moving & (before<len(self._anchors)) & (before%6==0)
        old = before[cardinal]//24*4 + before[cardinal]%24//6
        old_next = self._legacy_moves[old,a[cardinal]]
        after[cardinal] = old_next//4*24 + old_next%4*6
        other = np.flatnonzero(moving & ~cardinal)
        keys = [(int(before[i]),int(a[i])) for i in other]
        missing = sorted(set(keys).difference(self._edges))
        if missing:
            source = self._poses_at([n for n,_ in missing])
            moves = np.array([act for _,act in missing])
            poses, blocked, pictures, _ = self.service.step_many(source,moves)
            poses, blocked, pictures = np.asarray(poses),np.asarray(blocked),np.asarray(pictures)
            if (poses.shape != source.shape or blocked.shape != (len(moves),) or
                    pictures.shape != (len(moves),224,224,3) or pictures.dtype != np.uint8
                    or not np.isfinite(poses).all()):
                raise ValueError('Invalid native movement response')
            # Check BOTH distance and direction. An inadvertent cardinal snap would fail here.
            angles = np.deg2rad(source[:,3])
            expected = np.stack((np.sin(angles),np.cos(angles)),axis=1)*np.where(moves[:,None]==0,STEP,-STEP)
            delta = poses[:,[0,2]] - source[:,[0,2]]
            if (np.any(np.abs(delta - np.where(blocked[:,None],0.,expected)) > .001)
                    or np.any(np.abs(_angle_delta(poses[:,3],source[:,3])) > .02)):
                raise ValueError('Native scene returned unexpected translation or heading')
            for pair,p,hit,image in zip(missing,poses,blocked,pictures):
                node = pair[0] if hit else self._register(p)
                self._edges[pair] = node
                # Multiple physical transitions may revisit the same pose. The
                # first capture stays immutable for all lane and replay histories.
                if node >= len(self._anchors) and node not in self._pictures:
                    self._pictures[node] = image.copy()
        after[other] = [self._edges[p] for p in keys]
        missing_views = sorted({int(p) for p in after if p >= len(self._anchors) and p not in self._pictures})
        if missing_views:
            planned = self._poses_at(missing_views)
            actual,pics = self.service.render_many(planned)
            if (np.asarray(actual).shape != planned.shape or np.max(np.abs(actual[:,:3]-planned[:,:3]))>.001
                    or np.max(np.abs(_angle_delta(actual[:,3],planned[:,3])))>.02
                    or pics.shape!=(len(planned),224,224,3) or pics.dtype!=np.uint8):
                raise ValueError('Native camera returned an unexpected fine pose or image')
            for node,image in zip(missing_views,pics):
                self._pictures[node] = image.copy()

        transition=(idx,a,before,after)
        distance = self._center_distance(before,goals,transition=transition,phase='before')
        next_distance = self._center_distance(after,goals,transition=transition,phase='after')
        gyaw = self._anchors[self._goals[goals],3]
        old_error = np.abs(_angle_delta(before%24*15,gyaw))
        new_error = np.abs(_angle_delta(after%24*15,gyaw))
        near, stop_eligible = _stop_region(next_distance, new_error)
        stop = a == 4
        hit = moving & (after==before)
        success = stop & stop_eligible
        if self.reward_version == POTENTIAL_REWARD_VERSION:
            base, shaping, _, _ = potential_reward_components(
                distance, old_error, next_distance, new_error, stop, gamma=self.gamma)
            rewards = base + shaping
        else:
            rewards = distance-next_distance + near*np.deg2rad(old_error-new_error) + self.step_reward
            rewards += .5*self.success_reward*((stop & near).astype(float)+success)
        hit_gpu = torch.as_tensor(hit,device=self.device)
        if self.mask_enabled:
            allowed = self.allowed[idx]
            allowed[torch.as_tensor(~stop & ~hit,device=self.device)] = True
            allowed[torch.as_tensor(hit,device=self.device),torch.as_tensor(a[hit],device=self.device)] = False
            self.allowed[idx] = allowed
        pos = torch.as_tensor(after,device=self.device)
        self.pose_indices[idx] = pos
        self.history_pose_indices[idx,:-1] = self.history_pose_indices[idx,1:]
        self.history_pose_indices[idx,-1] = pos
        self.steps[idx] += 1
        term = torch.as_tensor(stop,device=self.device)
        self.last_success[idx] = torch.as_tensor(success,device=self.device)
        trunc = (self.steps[idx]>=self.max_steps) & ~term
        self.active[idx] = ~(term|trunc)
        return torch.as_tensor(rewards,dtype=torch.float32,device=self.device),term,trunc,hit_gpu
