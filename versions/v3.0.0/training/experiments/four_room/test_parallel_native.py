import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from . import parallel_native as native


class TwoNativeSlots(unittest.TestCase):
    def test_parallel_requests_reuse_two_players_and_isolate_each_scene(self):
        barrier = threading.Barrier(2)
        pipes = []
        scene_code = {s: i for i, s in enumerate(native.ROOM_SLOT, 1)}

        class TestTransport:
            def __init__(self, *, timeout):
                pipes.append(self)
                self.closed = False
                self.seen = []

            def _start(self):
                pass

            def _request(self, op, *, scene, exe, poses, actions):
                self.seen.append(scene)
                barrier.wait(timeout=3)
                rows = len(poses)
                rgb = bytes([scene_code[scene]]) * (rows * 224 * 224 * 3)
                return dict(poses=poses, blocked=[False]*rows), rgb

            def close(self):
                self.closed = True

        positions = np.asarray([[1., 2., 3., 15.]])
        with patch.object(native, "_Transport", TestTransport), ExitStack() as stack:
            rooms = {}
            for s in scene_code:
                rooms[s] = native.PairedRoomService(s, None)
                stack.callback(rooms[s].close)
            with ThreadPoolExecutor(max_workers=2) as pool:
                for pair in (("FloorPlan1", "FloorPlan201"), ("FloorPlan301", "FloorPlan401"),
                             ("FloorPlan1", "FloorPlan201")):
                    jobs = [pool.submit(rooms[scene].render_many, positions) for scene in pair]
                    events = []
                    for scene, job in zip(pair, jobs):
                        current, frames = job.result()
                        np.testing.assert_array_equal(current, positions)
                        self.assertTrue((frames == scene_code[scene]).all())
                        spans = rooms[scene].take_request_intervals()
                        self.assertEqual(len(spans), 1)
                        events.append(spans[0])
                    self.assertLess(max(s for s, _ in events), min(e for _, e in events))
            self.assertEqual(len(pipes), 2)
            for pipe in pipes:
                self.assertEqual(len({native.ROOM_SLOT[s] for s in pipe.seen}), 1)
            rooms["FloorPlan1"].close()
            self.assertFalse(any(p.closed for p in pipes))
        self.assertTrue(all(p.closed for p in pipes))
        self.assertTrue(all(s["clients"] == 0 for s in native.slot_status()))

    def test_failure_keeps_other_slot_available_and_never_retries_a_move(self):
        class BrokenTransport:
            def __init__(self, *, timeout):
                self._proc = None

            def _start(self):
                pass

            def _request(self, op, *, scene, **_):
                raise OSError(scene)

            def close(self):
                pass

        with patch.object(native, "_Transport", BrokenTransport):
            room = native.PairedRoomService("FloorPlan1", None)
            try:
                with self.assertRaises(OSError):
                    room.step_many([[0,0,0,15]], [0])
                states = native.slot_status()
                self.assertTrue(states[0]["failed"])
                self.assertFalse(states[1]["failed"])
                with self.assertRaisesRegex(RuntimeError, "restore the last committed"):
                    room.step_many([[0,0,0,15]], [0])
            finally:
                room.close()
        self.assertFalse(native.slot_status()[0]["failed"])


class FourNativeSlots(unittest.TestCase):
    def test_simultaneous_requests_stay_with_their_own_worker(self):
        barrier = threading.Barrier(4)
        transports = []

        class TestTransport:
            def __init__(self, *, timeout):
                self._proc = None
                self.scenes = []
                self.closed = False
                transports.append(self)

            def _start(self):
                pass

            def _request(self, op, *, scene, poses, **_):
                self.scenes.append(scene)
                barrier.wait(timeout=3)
                rgb = bytes([native.DEDICATED_SLOT[scene]]) * (len(poses) * 224 * 224 * 3)
                return dict(poses=poses, blocked=[False] * len(poses)), rgb

            def close(self):
                self.closed = True

        with patch.object(native, "_Transport", TestTransport), ExitStack() as stack:
            rooms = []
            for scene in native.DEDICATED_SLOT:
                room = native.SlottedRoomService(scene, None, native_player_slots=4)
                stack.callback(room.close)
                rooms.append(room)
            with self.assertRaisesRegex(RuntimeError, "switch Player layout"):
                native.PairedRoomService("FloorPlan1", None)
            self.assertEqual([r.slot_index for r in rooms], [0, 1, 2, 3])
            with ThreadPoolExecutor(max_workers=4) as pool:
                for _ in range(2):
                    jobs = [pool.submit(room.step_many, [[0,0,0,15]], [0]) for room in rooms]
                    intervals = []
                    for room, job in zip(rooms, jobs):
                        _, _, frames, _ = job.result()
                        self.assertTrue((frames == room.slot_index).all())
                        intervals.extend(room.take_request_intervals())
                    self.assertEqual(len(intervals), 4)
                    self.assertLess(max(s for s, _ in intervals), min(e for _, e in intervals))
            self.assertEqual(len(transports), 4)
            self.assertEqual({tuple(t.scenes) for t in transports}, {(r.scene, r.scene) for r in rooms})
            self.assertEqual([s["last_scene"] for s in native.slot_status()], [r.scene for r in rooms])
            rooms[0].close()
            self.assertEqual(sum(t.closed for t in transports), 1)
            self.assertEqual([s["clients"] for s in native.slot_status()], [0, 1, 1, 1])
        self.assertTrue(all(t.closed for t in transports))


if __name__ == "__main__":
    unittest.main()
