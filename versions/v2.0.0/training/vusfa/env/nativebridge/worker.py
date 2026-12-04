"""Runs under the isolated THOR interpreter. Unity owns the simulation."""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import traceback

import numpy as np

if __package__:
    from .wire import canonical_profile, check_locobot_geometry, read_message, write_message
else:
    from wire import canonical_profile, check_locobot_geometry, read_message, write_message


from ..paths import RUNTIME_ROOT

ROOT = RUNTIME_ROOT
ACTIONS = ("MoveAhead", "MoveBack", "RotateLeft", "RotateRight")
FIXED_PROFILES = {"locobot", "vacuum_static"}
DISK_PROFILES = {"vacuum_static", "vacuum_dynamic"}


def make_controller(**kwargs):
    from .thor_windows import create_controller

    return create_controller(**kwargs)


def checked(controller, name, **kwargs):
    event = controller.step(action=name, **kwargs)
    if not event.metadata["lastActionSuccess"]:
        raise RuntimeError(f"{name}: {event.metadata.get('errorMessage', '')}")
    return event


def get_frame(event, size):
    rgb = np.asarray(event.frame)
    if rgb.shape != (size, size, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Unexpected RGB shape/dtype: {rgb.shape}, {rgb.dtype}")
    return rgb.tobytes(order="C")


def object_poses(event):
    """Fingerprint all published object IDs and world poses at 1e-5 m / degree resolution."""
    bodies = event.metadata.get("objects")
    if not isinstance(bodies, list) or not bodies:
        raise RuntimeError("Fixed-layout scene returned no object poses for verification.")
    poses = []
    for body in bodies:
        pos, rot = body["position"], body["rotation"]
        poses.append((body["objectId"], *(round(pos[k] * 100000) for k in "xyz"),
                      *(round(rot[k] * 100000) % 36000000 for k in "xyz")))
    poses.sort()
    signature = hashlib.sha256(json.dumps(poses, separators=(",", ":")).encode()).hexdigest()
    return signature, poses


def validate_fixed_layout(scene, report):
    if (not isinstance(report, dict) or report.get("layoutSchema") != 1
            or report.get("fixedLayout") is not True or report.get("automaticPhysics") is not False):
        raise RuntimeError(f"Player did not confirm fixed layout schema 1 with automatic physics off: {report}")
    count = report.get("authoredCount")
    meters, degrees = report.get("authoredMaxMeters"), report.get("authoredMaxDegrees")
    if (type(count) is not int or count <= 0 or report.get("missingObjects") != 0
            or report.get("newObjects") != 0 or not isinstance(meters, (float, int))
            or not 0 <= meters <= 0.001 or not isinstance(degrees, (float, int)) or not 0 <= degrees <= 0.1):
        raise RuntimeError(f"{scene} differs from authored layout or lacks pose evidence: {report}")


def configure_disk(controller, scene, *, fixed):
    event = checked(controller, "ConfigureVacuumDisk", radius=0.17, bodyHeight=0.09,
                    cameraHeight=0.08, queryOnly=fixed)
    geometry = event.metadata.get("actionReturn")
    if (not isinstance(geometry, dict) or geometry.get("vacuumCollisionSchema") != 2
            or geometry.get("queryOnly") is not fixed):
        raise RuntimeError(f"{scene}: Player lacks required vacuum collision schema 2, queryOnly={fixed}: {geometry}")
    return event


def fixed_status(controller, scene):
    status = checked(controller, "GetFixedLayoutStatus")
    validate_fixed_layout(scene, status.metadata.get("actionReturn"))
    return status


def locobot_geometry(controller, scene):
    geometry = checked(controller, "GetLocobotGeometry").metadata["actionReturn"]
    check_locobot_geometry(geometry)
    return geometry


class Episode:
    def __init__(self, factory):
        self.factory = factory
        self.controller = None
        self.scene = None
        self.profile = None
        self.signatures = {}
        self.points = None
        self.layout = None
        self.active = False

    def check_layout(self, event):
        if self.profile not in FIXED_PROFILES:
            return
        actual = event.metadata.get("sceneName", "").removesuffix("_physics")
        if actual != self.scene.removesuffix("_physics"):
            raise RuntimeError(f"Expected scene {self.scene!r}, received {actual!r}")
        signature, poses = object_poses(event)
        expected, baseline = self.signatures.setdefault(self.scene, (signature, poses))
        if expected != signature:
            changed_ids = sorted({row[0] for row in set(poses).symmetric_difference(baseline)})
            raise RuntimeError(f"Static object poses changed in {self.scene}: expected {expected}, got {signature};"
                               f" changed objects: {changed_ids[:8]}")
        self.layout.update({"sceneSignature": signature, "objectCount": len(poses)})

    def enter_scene(self, cmd):
        profile = canonical_profile(cmd["profile"])
        fixed = profile in FIXED_PROFILES
        if self.profile is not None and profile != self.profile:
            self.close()
        self.profile = profile
        reloaded = self.controller is None or self.scene != cmd["scene"] or not fixed
        if self.controller is None:
            self.controller = self.factory(
                executable_path=cmd["executable"],
                fixed_layout=fixed,
                scene=cmd["scene"],
                width=self.size,
                height=self.size,
                gridSize=0.25,
                rotateStepDegrees=90,
                fieldOfView=90,
                renderDepthImage=False,
                renderInstanceSegmentation=False,
                **({"agentMode": "locobot", "applyActionNoise": False, "snapToGrid": False}
                   if profile == "locobot" else {}),
            )
        elif reloaded:
            event = self.controller.reset(scene=cmd["scene"])
            if not event.metadata["lastActionSuccess"]:
                raise RuntimeError(f"reset {cmd['scene']}: {event.metadata.get('errorMessage', '')}")
        self.scene = cmd["scene"]
        if reloaded:
            self.points = None
            self.geometry = None
            if profile == "locobot":
                self.geometry = locobot_geometry(self.controller, self.scene)
            elif profile in DISK_PROFILES:
                self.geometry = configure_disk(self.controller, self.scene, fixed=fixed).metadata["actionReturn"]
        self.layout = None
        if fixed:
            status = fixed_status(self.controller, self.scene)
            report = status.metadata.get("actionReturn")
            self.layout = {**report, "sceneReloaded": reloaded}
            self.check_layout(status)
        if self.points is None:
            name = "GetVacuumReachablePositions" if profile in DISK_PROFILES else "GetReachablePositions"
            event = checked(self.controller, name)
            self.check_layout(event)
            self.points = sorted(event.metadata["actionReturn"], key=lambda p: (p["x"], p["z"], p["y"]))
        if len(self.points) < 2:
            raise RuntimeError("The scene has fewer than two reachable points.")

    def reset(self, cmd):
        self.active = False
        self.size = cmd["size"]
        try:
            self.enter_scene(cmd)
        except Exception:
            self.close()
            raise
        self.max_steps = cmd["max_steps"]
        self.step_count = 0
        rng = random.Random(cmd["seed"])
        points = self.points
        fixed = cmd.get("goal_view")
        radius=cmd.get('start_radius')
        near_applied=False
        if radius is not None and (fixed is None or not math.isfinite(radius) or radius<=.125):
            raise ValueError('Near-start selection requires a qualified fixed goal and positive radius above 0.125 m.')
        self.match_goal_heading = bool(cmd.get("match_goal_heading", False))
        if fixed is None:
            start = rng.choice(points)
            eligible = [p for p in points if math.hypot(p["x"]-start["x"], p["z"]-start["z"]) > 0.125]
            if not eligible:
                raise RuntimeError("No reachable goal outside the success radius.")
            target, yaw = rng.choice(eligible), rng.randrange(4) * 90
        else:
            desired, yaw = fixed['position'], fixed['yaw']
            target = next((p for p in points if all(abs(p[k]-desired[k]) < 0.001 for k in ('x','y','z'))), None)
            if target is None or yaw not in (0, 90, 180, 270):
                raise ValueError(f"Fixed goal does not match a reachable cardinal view in {cmd['scene']}.")
            starts = [p for p in points if math.hypot(p['x']-target['x'], p['z']-target['z']) > 0.125]
            if not starts:
                raise RuntimeError("No reachable start outside the success radius.")
            if radius is not None:
                near=[p for p in starts if math.hypot(p['x']-target['x'],p['z']-target['z'])<=radius]
                if near:
                    starts=near
                    near_applied=True
            start = rng.choice(starts)
        goal_event = self.teleport(target, yaw)
        self.goal_yaw = goal_event.metadata['agent']['rotation']['y']
        self.target = dict(goal_event.metadata["agent"]["position"])
        goal_rgb = get_frame(goal_event, self.size)
        event = self.teleport(start, rng.randrange(4) * 90)
        if self.distance(event) <= 0.125:
            raise RuntimeError("Start and goal overlapped after teleport.")
        self.active = True
        info = self.info(event)
        info.update({"scene": cmd["scene"], "worker_python": sys.executable,"near_start_applied":near_applied,
                     "profile": self.profile, "geometry": self.geometry})
        return {"info": info}, get_frame(event, self.size) + goal_rgb

    def teleport(self, point, yaw):
        if self.profile == "stock":
            return checked(self.controller, "TeleportFull", position=point,
                           rotation={"x": 0, "y": yaw, "z": 0}, horizon=0, standing=True)
        if self.profile == "locobot":
            name = "Teleport"
            event = checked(self.controller, name, position=point,
                            rotation={"x": 0, "y": yaw, "z": 0}, horizon=0)
        else:
            name = "VacuumTeleport"
            event = checked(self.controller, name, position=point, yaw=yaw)
        self.check_layout(event)
        agent = event.metadata["agent"]
        if (any(abs(agent["position"][k] - point[k]) > 0.001 for k in "xyz")
                or abs((agent["rotation"]["y"] - yaw + 180) % 360 - 180) >= 0.01):
            raise RuntimeError(f"{name} did not reach its requested pose: {point}, {yaw}, actual {agent}")
        return event

    def distance(self, event):
        pos = event.metadata["agent"]["position"]
        return math.hypot(pos["x"] - self.target["x"], pos["z"] - self.target["z"])

    def info(self, event, motion_blocked=False):
        meta = event.metadata
        return {"distance_m": self.distance(event), "goal_position": self.target, "goal_heading_deg": self.goal_yaw,
                "position": meta["agent"]["position"], "heading_deg": meta["agent"]["rotation"]["y"],
                "camera_position": meta.get("cameraPosition"), "step": self.step_count,
                "last_action_success": bool(meta["lastActionSuccess"]),
                "action_error": meta.get("errorMessage", ""), "collided": meta.get("collided"),
                "motion_blocked": motion_blocked,
                "layout": self.layout}

    def step(self, index):
        if not self.active:
            raise RuntimeError("Call reset before stepping or after an episode ends.")
        if type(index) is not int or not 0 <= index < len(ACTIONS):
            raise ValueError(f"Invalid discrete action {index!r}")
        if self.profile in DISK_PROFILES:
            if index < 2:
                event = self.controller.step(action="VacuumMove", forward=index == 0)
            else:
                event = self.controller.step(action="VacuumRotate", right=index == 3)
        else:
            event = self.controller.step(action=ACTIONS[index])
        meta = event.metadata
        self.check_layout(event)
        if not meta["lastActionSuccess"] and meta.get("errorCode") in {
            "InvalidAction", "MissingArguments", "AmbiguousAction", "InvalidArgument",
        }:
            raise RuntimeError(f"Action dispatch failed: {meta.get('errorMessage')}")
        self.step_count += 1
        yaw_error = abs((meta['agent']['rotation']['y'] - self.goal_yaw + 180) % 360 - 180)
        reached = self.distance(event) <= 0.125 and (not self.match_goal_heading or yaw_error < 1.0)
        timeout = self.step_count >= self.max_steps and not reached
        self.active = not (reached or timeout)
        reward = 1.0 if reached else -0.01
        message = meta.get("errorMessage") or ""
        blocked = index < 2 and not meta["lastActionSuccess"] and (
            (" is blocking Agent " in message and " from moving by " in message)
            or message.startswith("Scene bounds do not contain target position:")
            or message == "Vacuum move blocked.")
        if self.profile == "locobot" and not meta["lastActionSuccess"] and not blocked:
            raise RuntimeError(f"Unexpected LoCoBot {ACTIONS[index]} failure: {message}")
        return {"reward": reward, "terminated": reached, "truncated": timeout,
                "info": self.info(event, motion_blocked=blocked)}, get_frame(event, self.size)

    def close(self):
        if self.controller is not None:
            self.controller.stop()
            self.controller = None
        self.scene = None
        self.points = None


def serve(factory=make_controller):
    # Preserve only this private duplicate for frames. Third-party prints and
    # inherited native stdout handles must go to the worker log instead.
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    episode = Episode(factory)
    try:
        while True:
            try:
                cmd, _ = read_message(sys.stdin.buffer)
            except EOFError:
                break
            try:
                op = cmd.get("op")
                if op == "close":
                    episode.close()
                    write_message(out, {"ok": True, "id": cmd["id"]})
                    break
                if op == "reset":
                    data, body = episode.reset(cmd)
                elif op == "step":
                    data, body = episode.step(cmd["action"])
                else:
                    raise ValueError(f"Unknown operation {op!r}")
                write_message(out, {"ok": True, "id": cmd["id"], **data}, body)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                episode.active = False
                write_message(out, {"ok": False, "id": cmd["id"], "error": f"{type(exc).__name__}: {exc}"})
    finally:
        episode.close()
        out.close()


if __name__ == "__main__":
    serve()

