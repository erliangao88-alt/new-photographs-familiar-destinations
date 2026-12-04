"""Launch the local AI2-THOR Win64 player from its isolated Python environment."""
import os
from pathlib import Path
import sys

from ..paths import RUNTIME_ROOT

ROOT = RUNTIME_ROOT
SOURCE = ROOT / "source"

# Use this checkout's native-Windows fixes in preference to the PyPI wheel.
sys.path.insert(0, str(SOURCE))
import ai2thor.controller
from ai2thor.controller import Controller
from ai2thor.wsgi_server import WsgiServer

if Path(ai2thor.controller.__file__).resolve() != SOURCE / "ai2thor" / "controller.py":
    raise ImportError("Import thor_windows before the PyPI ai2thor package in a fresh worker.")


class WindowsController(Controller):
    def _start_unity_thread(self, env, width, height, server_params, image_name):
        child_env = dict(env, AI2THOR_FIXED_LAYOUT='1' if self.fixed_layout else '0')
        return super()._start_unity_thread(child_env, width, height, server_params, image_name)

    def reset(self, scene=None, **init_params):
        if self.fixed_layout:
            init_params['autoSimulation'] = False
        return super().reset(scene=scene, **init_params)

    @property
    def base_dir(self):
        return str(ROOT / "runtime")


def create_controller(executable_path, *, fixed_layout=True, **kwargs):
    """Start a local player and return the initialized AI2-THOR Controller."""
    if os.name != "nt":
        raise OSError("This launcher requires Windows.")
    player = Path(executable_path).expanduser().resolve()
    if not player.is_file():
        raise FileNotFoundError(f"AI2-THOR Windows player not found: {player}")
    if player.suffix.lower() != ".exe":
        raise ValueError(f"Expected a Win64 .exe player: {player}")
    kwargs.setdefault("scene", "FloorPlan1")
    kwargs.setdefault("host", "127.0.0.1")
    kwargs.setdefault("server_class", WsgiServer)
    controller = WindowsController.__new__(WindowsController)
    controller.fixed_layout = fixed_layout
    if fixed_layout:
        kwargs['autoSimulation'] = False
    try:
        WindowsController.__init__(controller, local_executable_path=str(player), **kwargs)
    except BaseException:
        if getattr(controller, "server", None) is not None:
            controller.stop()
        raise
    return controller
