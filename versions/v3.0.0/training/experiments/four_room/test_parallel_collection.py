"""Exercise paired barriers, room-level recovery seeds, IPC telemetry and worker failures."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from threading import Barrier
from time import perf_counter, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .environment import SCENES
from .collection import FourCollectors
from .parallel_collection import FourWayCollectors, PairwiseCollectors, _RoomSamplingRNG, _all_ipc_overlap, _ipc_overlap


class RecordingService:
    def __init__(self):
        self.intervals = []

    def scene_lease(self):
        return nullcontext()

    def take_request_intervals(self):
        intervals, self.intervals = self.intervals, []
        return intervals


class FakeCollector:
    def __init__(self, scene, gate, fail=False):
        self.room = SimpleNamespace(scene=scene, device='cpu', service=RecordingService())
        self.gate, self.fail, self.round_number = gate, fail, 6
        self.done = False

    def collect(self):
        a = perf_counter()
        self.gate.wait(timeout=3)
        sleep(.02)
        self.room.service.intervals.append((a, perf_counter()))
        self.done=True
        if self.fail:
            raise RuntimeError('Native failure in one room')
        return torch.randn(12)


def mock_group(pool, fail=False):
    collector = PairwiseCollectors.__new__(PairwiseCollectors)
    collector.model = torch.nn.Linear(2, 2)
    collector.round_number, collector.seed, collector.pool = 6, 351, pool
    gates = [Barrier(2), Barrier(2)]
    collector.parts = [FakeCollector(scene, gates[i//2], fail=fail and i==0)
                       for i, scene in enumerate(SCENES)]
    return collector


class PairedCollectionTest(unittest.TestCase):
    def test_pair_barrier_and_native_overlap(self):
        with ThreadPoolExecutor(2) as pool:
            collector = mock_group(pool)
            results = list(collector._room_rollouts())
            self.assertEqual([p.room.scene for _, p, _ in results],list(SCENES))
            first, second = collector.pair_metrics
            self.assertLessEqual(first['ended_seconds'], second['began_seconds'])
            for row in (first, second):
                self.assertEqual(row['native_request_counts'], [1, 1])
                self.assertGreater(row['native_overlap_seconds'], .01)
            self.assertFalse(collector.model.training)
            self.assertNotEqual(results[0][2].tolist(), results[1][2].tolist())
            # Repeating the same restored round reproduces the native-independent draws.
            repeated = list(collector._room_rollouts())
            for item, other in zip(results,repeated):
                self.assertTrue(torch.equal(item[2], other[2]))

    def test_failed_worker_joins_peer_and_skips_later_pair(self):
        with ThreadPoolExecutor(2) as pool:
            c = mock_group(pool, fail=True)
            with self.assertRaisesRegex(RuntimeError,'Native failure'):
                list(c._room_rollouts())
            self.assertEqual([p.done for p in c.parts], [True,True,False,False])

    def test_sampling_generators_do_not_consume_the_cpu_ppo_generator(self):
        baseline = torch.get_rng_state().clone()
        for attempt in range(2):
            with _RoomSamplingRNG('cpu',351,7,1):
                noise = torch.randn(64)
                actions = torch.multinomial(torch.ones((64, 5)), 1, replacement=True)
            if attempt == 0:
                first = noise, actions
            else:
                self.assertTrue(torch.equal(first[0], noise))
                self.assertTrue(torch.equal(first[1], actions))
        self.assertTrue(torch.equal(baseline,torch.get_rng_state()))
        self.assertEqual(_ipc_overlap([(1,2), (4,6)], [(1.5,3), (4.5,5), (5.25,6)]), 1.75)


def mock_four_way(stack, *, failing_room=None, slots=(0, 1, 2, 3)):
    # Exercise the actual thread-pool constructor, with four fake native IPC
    # requests that can complete only if the scheduler starts every room.
    def initialize(self, *args, **kwargs):
        self.round_number = 6
        gate = Barrier(4)
        self.parts = [FakeCollector(scene, gate, i == failing_room) for i, scene in enumerate(SCENES)]
        for part, slot in zip(self.parts, slots):
            part.room.service.slot_index = slot
    rooms = SimpleNamespace(rooms=dict.fromkeys(SCENES), collector_cleanup=stack)
    with patch.object(FourCollectors, '__init__', initialize):
        return FourWayCollectors(rooms, torch.nn.Linear(2, 2), None, {'seed': 351}, sf_teacher=None)


class FourWayCollectionTest(unittest.TestCase):
    def test_single_wave_and_reproducible_room_draws_across_schedules(self):
        with ExitStack() as stack:
            collector = mock_four_way(stack)
            four_result = list(collector._room_rollouts())
            self.assertEqual([part.room.scene for _, part, _ in four_result], list(SCENES))
            m = collector.wave_metrics
            self.assertEqual(m['worker_count'], 4)
            self.assertEqual(m['native_request_counts'], [1]*4)
            self.assertGreater(m['native_four_way_overlap_seconds'], .01)
            self.assertGreaterEqual(m['collector_four_way_overlap_seconds'],m['native_four_way_overlap_seconds'])
            self.assertGreaterEqual(m['wall_seconds'], max(m['collector_seconds']))
            with ThreadPoolExecutor(2) as pool:
                pair_result = list(mock_group(pool)._room_rollouts())
            for four, pair in zip(four_result, pair_result):
                self.assertTrue(torch.equal(four[2], pair[2]))

    def test_all_peers_joined_on_failure(self):
        with ExitStack() as stack:
            c = mock_four_way(stack, failing_room=1)
            with self.assertRaisesRegex(RuntimeError,'Native failure'):
                list(c._room_rollouts())
            self.assertTrue(all(p.done for p in c.parts))
            self.assertFalse(hasattr(c,'wave_metrics'))

    def test_unique_slots_required(self):
        with ExitStack() as stack:
            with self.assertRaisesRegex(ValueError, 'distinct native slots'):
                mock_four_way(stack,slots=(0, 1, 0, 1))

    def test_native_four_way_excludes_partial_and_touching_intervals(self):
        self.assertEqual(_all_ipc_overlap([[(0,4)], [(1,5)], [(2,6)], [(3,4), (4,7)]]), 1.)
        self.assertEqual(_all_ipc_overlap([[(0,4)], [(1,5)], [(2,6)], [(4,7)]]), 0.)
        self.assertEqual(_all_ipc_overlap([[(0,4)], [(1,5)], [(2,6)], []]), 0.)


if __name__ == '__main__':
    unittest.main()
