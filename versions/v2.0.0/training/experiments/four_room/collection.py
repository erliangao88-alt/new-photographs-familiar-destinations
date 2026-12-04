"""Room-local episodes and a single frozen-policy PPO rollout across all rooms."""
from contextlib import ExitStack

import torch

from vusfa.rollout import Collector, Rollout, navigation_progress
from vusfa.rollout_diagnostics import summarize_diagnostics, pack_rollout_cpu
from experiments.kitchen_multigoal.multigoal import AllKitchenGoals


class AllRoomGoals(AllKitchenGoals):
    active_goal_indices = tuple(range(20))

    def observe(self, row, episodes):
        result = super().observe(row, episodes)
        if 'collection_wave' in row:
            wave = row['collection_wave']
            print(f"四房同时采样 | 原生请求四方共同重叠 {wave['native_four_way_overlap_seconds']:.1f} 秒"
                  f" | 四房采样用时 {wave['wall_seconds']:.1f} 秒", flush=True)
        if 'collection_pairs' in row:
            durations = [p['native_overlap_seconds'] for p in row['collection_pairs']]
            print(f"双房并行 | 原生请求重叠：厨房和客厅 {durations[0]:.1f} 秒，"
                  f"卧室和浴室 {durations[1]:.1f} 秒", flush=True)
        for scene, metrics in row['room_metrics'].items():
            counts = zip(metrics['goal_success_counts'], metrics['goal_completed_counts'])
            summary = ' / '.join(f'{s}:{n}' for s, n in counts)
            print(f"第{row['round']}轮 {scene} 每目标成功:已结束  {summary}", flush=True)
        return result


class Rooms:
    def __init__(self, config, device):
        from .environment import make_room
        self.rooms = {}
        self.collector_cleanup = ExitStack()
        try:
            for scene in config['scenes']:
                self.rooms[scene] = make_room(config, device, scene)
        except BaseException:
            self.close()
            raise

    def close(self):
        with ExitStack() as cleanup:
            for room in self.rooms.values():
                cleanup.callback(room.close)
            self.collector_cleanup.close()


class FourCollectors:
    def __init__(self, room, model, vision, config, *, sf_teacher):
        self.room = room
        self.sf_teacher = sf_teacher
        self.round_number = 0
        self.goal_curriculum = AllRoomGoals(config['goal_curriculum'])
        self.parts = []
        for single in room.rooms.values():
            local = dict(config, lanes=single.lanes, scene=single.scene,
                         feature_cache_size=config['feature_cache_size']//len(room.rooms))
            self.parts.append(Collector(single, model, vision, local, sf_teacher=sf_teacher))

    def _room_rollouts(self):
        for number, part in enumerate(self.parts):
            with part.room.service.scene_lease():
                record = part.collect()
            yield number, part, record

    def collect(self):
        records, episodes, rooms = [], [], {}
        fingerprint = None
        for number, part, record in self._room_rollouts():
            if fingerprint is not None and fingerprint != record.policy_fingerprint:
                raise RuntimeError('Model changed during multiroom collection')
            fingerprint = record.policy_fingerprint
            scene = part.room.scene
            rooms[scene] = record.metrics
            data = record.tensors
            data['room_index'] = torch.full_like(data['goal_index'], number)
            data['goal_index'] += number * 5
            data['lane_id'] += number * part.room.lanes
            chunks = data['behavior_chunk']
            data['behavior_chunk'] = chunks * len(self.parts) + number
            for episode in record.episodes:
                episodes.append(dict(episode, scene=scene, local_lane=episode['lane'],
                                     local_goal_index=episode['goal_index'],
                                     lane=number*part.room.lanes+episode['lane'],
                                     goal_index=number*5+episode['goal_index']))
            records.append(data)
        # Release each group of source tensors as soon as its joint tensor is built.
        batch = {key: torch.cat([row.pop(key) for row in records]) for key in tuple(records[0])}
        samples = len(batch['actions'])
        metrics = dict(room_metrics=rooms, samples=samples)
        for key in ('successes','completed_episodes','timeouts','blocked_moves',
                    'near_misaligned_steps','near_misaligned_stops'):
            metrics[key] = sum(row[key] for row in rooms.values())
        metrics['near_misaligned_stop_rate'] = (metrics['near_misaligned_stops']/metrics['near_misaligned_steps']
                                                if metrics['near_misaligned_steps'] else None)
        for key in ('mean_reward','mean_value','mean_return_target','value_target_mae',
                    'mean_goal_kl_nats','mean_goal_kl_per_dim'):
            metrics[key] = sum(row[key]*row['samples'] for row in rooms.values())/samples
        metrics['action_counts'] = torch.bincount(batch['actions'], minlength=5).tolist()
        for metric, key in [('rollout_pure_action_probs','old_pure_policy_probs'),
                            ('rollout_behavior_action_probs','old_policy_probs')]:
            metrics[metric] = batch[key].mean(0).tolist()
        metrics.update(summarize_diagnostics(batch, episodes, 20))
        metrics.update(navigation_progress(batch, episodes))
        self.round_number += 1
        for part in self.parts:
            part.goal_curriculum.completed_rounds = self.round_number
        return Rollout(batch, metrics, episodes, fingerprint)


def pack_multiroom(rollout):
    # The native resolvers and route graph consume local IDs. Scope their IDs only
    # in the serialized table, where rows from different rooms share one index.
    data = dict(rollout.tensors)
    room = data['room_index']
    for key in ('state_node_ids','next_state_node_ids','goal_node_id'):
        ids = data[key]
        shape = (len(room),) + (1,)*(ids.ndim-1)
        data[key] = ids*4 + room.reshape(shape)
    result = pack_rollout_cpu(Rollout(data, rollout.metrics, rollout.episodes, rollout.policy_fingerprint))
    result['scene_id_encoding'] = 'archive node = native room-local node * 4 + room_index'
    return result
