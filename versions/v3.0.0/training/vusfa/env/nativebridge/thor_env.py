"""Gymnasium adapter for a separate, local Windows AI2-THOR process."""

import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading

import gymnasium as gym
from gymnasium import spaces
import numpy as np

if __package__:
    from .wire import LOCOBOT_BUILD, canonical_profile, read_message, write_message
else:
    from wire import LOCOBOT_BUILD, canonical_profile, read_message, write_message


HERE = Path(__file__).resolve().parent
from ..paths import PROJECT_ROOT, RUNTIME_ROOT

ROOT = PROJECT_ROOT


def select_player(builds, profile="locobot"):
    if canonical_profile(profile) == "locobot":
        return Path(builds) / LOCOBOT_BUILD / "AI2THOR.exe"
    full = Path(builds) / "ithor"
    files = (full / "AI2THOR.exe", full / "UnityPlayer.dll", full / "AI2THOR_Data" / "data.unity3d")
    if all(path.is_file() and path.stat().st_size > 0 for path in files):
        return files[0]
    return Path(builds) / "FloorPlan1" / "AI2THOR.exe"


DEFAULT_EXE = select_player(RUNTIME_ROOT / "builds")
DEFAULT_PYTHON = RUNTIME_ROOT / ".venv" / "Scripts" / "python.exe"
ACTION_NAMES = ("forward", "backward", "left", "right")


class ThorImageGoalEnv(gym.Env):
    """One externally simulated image-goal episode with sparse arrival reward."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, scene="FloorPlan1", size=224, max_steps=500, profile="locobot",
                 executable=None, worker_python=DEFAULT_PYTHON,
                 timeout=120.0, render_mode=None, visible_player=False):
        super().__init__()
        if not 32 <= size <= 1024 or max_steps < 1 or timeout <= 0:
            raise ValueError("Invalid image size, episode length, or worker timeout.")
        if render_mode not in {None, "rgb_array"}:
            raise ValueError("Unknown render mode.")
        self.scene = scene
        self.size = size
        self.max_steps = max_steps
        self.profile = canonical_profile(profile)
        self.executable = Path(executable or select_player(RUNTIME_ROOT / "builds", self.profile)).resolve()
        self.worker_python = Path(worker_python).resolve()
        self.timeout = timeout
        self.render_mode = render_mode
        self.visible_player = visible_player
        self.shape = (size, size, 3)
        self.observation_space = spaces.Dict({
            key: spaces.Box(0, 255, self.shape, dtype=np.uint8)
            for key in ("rgb", "goal_rgb")
        })
        self.action_space = spaces.Discrete(len(ACTION_NAMES))
        self._proc = None
        self._counter = 0
        self._goal = self._rgb = None
        self._active = False
        self.log_path = None

    def _worker_payload(self):
        return [str(self.worker_python), "-u", str(HERE / "worker.py")]

    def _worker_command(self):
        payload = self._worker_payload()
        if os.name == "nt" and not self.visible_player:
            return [str(self.worker_python), str(HERE / "private_desktop.py"), "--stdio", "--", *payload]
        return payload

    def _start(self):
        if self._proc is not None:
            return
        logs = HERE / "logs"
        logs.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix="worker_", suffix=".log", dir=logs, delete=False) as log:
            self.log_path = Path(log.name)
            self._proc = subprocess.Popen(
                self._worker_command(), cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        self._responses = queue.Queue()
        threading.Thread(target=self._read_loop, args=(self._proc.stdout, self._responses),
                         daemon=True).start()

    @staticmethod
    def _read_loop(stdout, responses):
        try:
            while True:
                responses.put(read_message(stdout))
        except Exception as exc:
            responses.put(exc)
        finally:
            stdout.close()

    def _request(self, op, **kwargs):
        self._counter += 1
        try:
            write_message(self._proc.stdin, {"id": self._counter, "op": op, **kwargs})
            reply = self._responses.get(timeout=self.timeout)
            if isinstance(reply, Exception):
                raise reply
            meta, body = reply
            if meta.get("id") != self._counter:
                raise ValueError("Worker response ID mismatch.")
        except (EOFError, OSError, ValueError, queue.Empty) as exc:
            self._abort()
            raise RuntimeError(f"THOR worker failed during {op}. See {self.log_path}") from exc
        if not meta["ok"]:
            self._active = False
            raise RuntimeError(f"THOR {op}: {meta['error']}. See {self.log_path}")
        return meta, body

    def _observation(self, body, reset=False):
        frame_size = self.size * self.size * 3
        if len(body) != (2 if reset else 1) * frame_size:
            self._abort()
            raise ValueError("Incorrect RGB payload length.")
        data = np.frombuffer(body, dtype=np.uint8)
        if reset:
            self._goal = data[frame_size:].reshape(self.shape).copy()
        self._rgb = data[:frame_size].reshape(self.shape).copy()
        return {"rgb": self._rgb.copy(), "goal_rgb": self._goal.copy()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._active = False
        options = {} if options is None else dict(options)
        if set(options) - {"scene", "goal_view", "match_goal_heading", "start_radius"}:
            raise ValueError("Unknown AI2-THOR reset option.")
        self._start()
        meta, body = self._request(
            "reset", executable=str(self.executable), scene=options.get("scene", self.scene),
            size=self.size, max_steps=self.max_steps, profile=self.profile,
            goal_view=options.get("goal_view"), match_goal_heading=bool(options.get("match_goal_heading", False)),
            start_radius=options.get('start_radius'),
            seed=int(self.np_random.integers(0, 2**32)),
        )
        obs = self._observation(body, reset=True)
        self._active = True
        return obs, meta["info"]

    def step(self, action):
        if not self._active:
            raise gym.error.ResetNeeded("Call reset before stepping.")
        if not self.action_space.contains(action):
            raise ValueError(f"Action is outside {self.action_space}: {action}")
        meta, body = self._request("step", action=int(action))
        obs = self._observation(body)
        self._active = not (meta["terminated"] or meta["truncated"])
        return obs, meta["reward"], meta["terminated"], meta["truncated"], meta["info"]

    def render(self):
        return None if self._rgb is None else self._rgb.copy()

    def _abort(self):
        self._active = False
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=15, check=False, creationflags=subprocess.CREATE_NO_WINDOW)
            if proc.poll() is None:
                proc.kill()
        proc.wait(timeout=15)
        proc.stdin.close()

    def close(self):
        self._active = False
        if self._proc is not None:
            try:
                self._request("close")
                self._proc.wait(timeout=15)
            finally:
                self._abort()

