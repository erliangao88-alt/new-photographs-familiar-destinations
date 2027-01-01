"""Bounded independent Unity Players for the four-room navigation experiment."""
import atexit
from collections import deque
from contextlib import contextmanager
import threading
from time import perf_counter

import numpy as np

from vusfa.env.fine_native import _Transport
from vusfa.env.nativebridge.thor_env import DEFAULT_EXE


ROOM_SLOT = {"FloorPlan1": 0, "FloorPlan201": 1, "FloorPlan301": 0, "FloorPlan401": 1}
DEDICATED_SLOT = {"FloorPlan1": 0, "FloorPlan201": 1, "FloorPlan301": 2, "FloorPlan401": 3}
_ROOM_LAYOUTS = {2: ROOM_SLOT, 4: DEDICATED_SLOT}


class _Slot:
    def __init__(self):
        self.lock = threading.RLock()
        self.clients = 0
        self.transport = None
        self.last_scene = None
        self.failed = False

    def get_transport(self):
        # The caller holds the slot's lease. A failed native request is never replayed.
        if self.failed:
            raise RuntimeError("Native renderer failed; restore the last committed round")
        if self.transport is None:
            self.transport = _Transport(timeout=240.)
            self.transport._start()
        return self.transport

    def close(self):
        with self.lock:
            if self.transport is not None:
                self.transport.close()
                self.transport = None
            self.last_scene = None
            self.failed = False


_SLOTS = tuple(_Slot() for _ in range(4))
_layout_lock = threading.Lock()
_layout = 2
_open_handles = 0
for _slot in _SLOTS:
    atexit.register(_slot.close)


def slot_status(native_player_slots=None):
    """Return the worker-wrapper PID and most recent scene for each native slot."""
    with _layout_lock:
        width = _layout if native_player_slots is None else native_player_slots
    if width not in _ROOM_LAYOUTS:
        raise ValueError("Expected two or four native Player slots")
    result = []
    for i, slot in enumerate(_SLOTS[:width]):
        with slot.lock:
            proc = slot.transport._proc if slot.transport is not None else None
            result.append(dict(slot=i, worker_pid=proc.pid if proc and proc.poll() is None else None,
                               last_scene=slot.last_scene, clients=slot.clients, failed=slot.failed))
    return result


class SlottedRoomService:
    def __init__(self, scene, field, native_player_slots=2):
        global _layout, _open_handles
        self.scene = scene
        self.field = field
        self.closed = False
        if native_player_slots not in _ROOM_LAYOUTS:
            raise ValueError("Expected two or four native Player slots")
        self.slot_index = _ROOM_LAYOUTS[native_player_slots][scene]
        self._slot = _SLOTS[self.slot_index]
        self._intervals = deque(maxlen=8192)
        # Another room may bind the same layout while requests are in flight.
        # Changing the routing of a live slot requires closing all existing handles.
        with _layout_lock:
            if _open_handles and native_player_slots != _layout:
                raise RuntimeError("Cannot switch Player layout while room handles are open")
            _layout = native_player_slots
            _open_handles += 1
        with self._slot.lock:
            self._slot.clients += 1

    @contextmanager
    def scene_lease(self):
        with self._slot.lock:
            if self.closed:
                raise RuntimeError("Closed native room handle")
            yield

    def take_request_intervals(self):
        """Consume successful per-chunk native IPC spans on the host monotonic clock."""
        with self._slot.lock:
            intervals = list(self._intervals)
            self._intervals.clear()
            return intervals

    def _call(self, op, poses, actions=None):
        poses = np.asarray(poses, dtype=np.float64)
        if poses.ndim != 2 or poses.shape[1] != 4 or not np.isfinite(poses).all():
            raise ValueError("Expected finite X,Y,Z,heading poses")
        n = len(poses)
        if actions is not None:
            actions = np.asarray(actions)
            if actions.shape != (n,) or actions.dtype.kind not in "iu" or np.any((actions < 0) | (actions > 4)):
                raise ValueError("Expected one native navigation action per pose")
        actual = np.empty((n,4), dtype=np.float32)
        blocked = np.empty(n, dtype=np.bool_)
        frames = np.empty((n,224,224,3), dtype=np.uint8)
        with self.scene_lease():
            if not n:
                return actual, blocked, frames
            try:
                transport = self._slot.get_transport()
                for i in range(0,n,48):
                    sl = slice(i,min(i+48,n))
                    started = perf_counter()
                    meta, raw = transport._request(
                        op, scene=self.scene, exe=str(DEFAULT_EXE), poses=poses[sl].tolist(),
                        actions=actions[sl].tolist() if actions is not None else None,
                    )
                    finished = perf_counter()
                    actual[sl] = meta["poses"]
                    blocked[sl] = meta["blocked"]
                    frames[sl] = np.frombuffer(raw, dtype=np.uint8).reshape(sl.stop-i,224,224,3)
                    self._slot.last_scene = self.scene
                    self._intervals.append((started, finished))
            except BaseException:
                self._slot.failed = True
                raise
        return actual, blocked, frames

    def render_many(self, poses):
        actual, _, frames = self._call("render", poses)
        return actual, frames

    def step_many(self, poses, actions, goals=None):
        actual, blocked, frames = self._call("step", poses, actions)
        distances = self.distances_many(actual, goals) if goals is not None else None
        return actual, blocked, frames, distances

    def distances_many(self, poses, goals):
        with self.scene_lease():
            return self.field.many(poses, goals)

    def close(self):
        global _open_handles
        with self._slot.lock:
            if self.closed:
                return
            if self._slot.clients == 1:
                try:
                    self._slot.close()
                except BaseException:
                    # Keep the final handle bound so teardown can be retried safely.
                    self._slot.failed = True
                    raise
            self.closed = True
            self._intervals.clear()
            self._slot.clients -= 1
            with _layout_lock:
                _open_handles -= 1


# Previous two-slot callers keep the same default mapping.
PairedRoomService = SlottedRoomService
