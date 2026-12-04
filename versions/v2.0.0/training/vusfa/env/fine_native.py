"""Process-shared hidden Unity renderer for exact off-grid LoCoBot observations."""
import atexit
import threading
from contextlib import contextmanager

import numpy as np

from .nativebridge.thor_env import DEFAULT_EXE, ThorImageGoalEnv


class _Transport(ThorImageGoalEnv):
    def _worker_payload(self):
        return [str(self.worker_python), '-u', '-B', '-m', 'vusfa.env.nativebridge.fine_worker']


_lock = threading.RLock()
_transport = None
_clients = 0


def _shutdown():
    global _transport
    with _lock:
        if _transport is not None:
            pipe, _transport = _transport, None
            pipe.close()


atexit.register(_shutdown)


class NativeFineService:
    """Dedicate one scene handle per logical room, sharing a bounded single Player."""
    def __init__(self, scene):
        global _clients
        self.scene = scene
        self.closed = False
        with _lock:
            _clients += 1

    def close(self):
        global _clients
        with _lock:
            if not self.closed:
                self.closed = True
                _clients -= 1
                if _clients == 0:
                    _shutdown()

    @contextmanager
    def scene_lease(self):
        """Keep a full reset/observation wave on one scene before releasing the native renderer."""
        with _lock:
            if self.closed:
                raise RuntimeError('Closed native room handle.')
            yield

    def _call(self, op, poses, actions=None):
        global _transport
        poses = np.asarray(poses, dtype=np.float64)
        if poses.ndim != 2 or poses.shape[1] != 4 or not np.isfinite(poses).all():
            raise ValueError('Expected N finite x,y,z,yaw poses.')
        n = len(poses)
        if actions is not None:
            actions = np.asarray(actions)
            if actions.shape != (n,) or actions.dtype.kind not in 'iu' or ((actions<0)|(actions>4)).any():
                raise ValueError('Supply one valid action id per pose.')
        actual = np.empty((n,4),np.float32)
        blocked = np.empty(n,np.bool_)
        rgb = np.empty((n,224,224,3),np.uint8)
        with _lock:
            if self.closed:
                raise RuntimeError('Closed native room handle.')
            if _transport is None:
                _transport = _Transport(timeout=240.)
                _transport._start()
            for i in range(0,n,48):
                sl = slice(i,min(i+48,n))
                meta,raw = _transport._request(op,scene=self.scene,exe=str(DEFAULT_EXE),
                    poses=poses[sl].tolist(), actions=actions[sl].tolist() if actions is not None else None)
                actual[sl] = meta['poses']
                blocked[sl] = meta['blocked']
                rgb[sl] = np.frombuffer(raw,dtype=np.uint8).reshape(-1,224,224,3)
        return actual,blocked,rgb

    def render_many(self, poses):
        actual,_,rgb = self._call('render',poses)
        return actual,rgb

    def step_many(self, poses, actions, goals=None):
        actual,blocked,rgb = self._call('step',poses,actions)
        meters = self.distances_many(actual, goals) if goals is not None else None
        return actual,blocked,rgb,meters

    def distances_many(self, poses, goals):
        from .fine_distance_field import load_field
        if self.closed:
            raise RuntimeError('Closed native room handle.')
        return load_field(self.scene).many(poses,goals)
