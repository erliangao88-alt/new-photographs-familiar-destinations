"""Four independent logical rooms with bounded native Unity renderers."""
import json
from pathlib import Path

import numpy as np
import shapely

from vusfa.env.fine_distance_field import CollisionField, verify_distance_fields
from vusfa.env.fine_env import FineRoom, POTENTIAL_REWARD_VERSION
from vusfa.env.fine_native import NativeFineService
from vusfa.env.protocol import verify_file
from vusfa.environment import WINDOW_GOAL_POSE_INDICES


SCENES = ("FloorPlan1", "FloorPlan201", "FloorPlan301", "FloorPlan401")
ASSET_ROOT = Path(__file__).resolve().parent / "assets"


def read_catalog():
    rooms = json.loads((ASSET_ROOT / "catalog.json").read_bytes())["rooms"]
    if set(rooms) != set(SCENES):
        raise ValueError("Expected the kitchen, living room, bedroom and bathroom catalogs")
    if tuple(rooms["FloorPlan1"]["goal_pose_indices"]) != WINDOW_GOAL_POSE_INDICES:
        raise ValueError("The kitchen must retain the five baseline targets in order")
    return rooms


def _room_assets(scene, record):
    anchors = Path(record["anchors"])
    cardinal = Path(record["cardinal"])
    if cardinal.name != scene + ".npz":
        raise ValueError(f"{scene}: cardinal transition table belongs to another scene")
    original = json.loads((anchors / (scene + ".json")).read_bytes())
    if original["scene"] != scene:
        raise ValueError(f"{scene}: anchor metadata belongs to another scene")
    for path, key, published in [
        (anchors / (scene + ".poses.npy"), "pose_sha256", "pose_sha256"),
        (anchors / (scene + ".rgb.npy"), "rgb_sha256", "rgb_sha256"),
        (cardinal, "legacy_sha256", "cardinal_sha256"),
    ]:
        if original[key] != record[published]:
            raise ValueError(f"{scene}: selected-goal catalog names a different {path.name}")
        verify_file(path, original[key])
    manifest = verify_distance_fields([scene], anchors)
    if manifest["scenes"][scene]["field"] != record["field_sha256"]:
        raise ValueError(f"{scene}: collision field changed after target qualification")
    with np.load(anchors / (scene + ".field.npz"), allow_pickle=False) as data:
        field = CollisionField(
            shapely.from_wkb(data["boundary"].tobytes()), data["vertices"], data["graph"],
            data["origin"], float(data["spacing"]),
        )
    return anchors, cardinal, field


class RoomService(NativeFineService):
    """Render and move through the shared Player, score against this room's field."""

    def __init__(self, scene, field):
        super().__init__(scene)
        self.field = field

    def distances_many(self, poses, goals):
        if self.closed:
            raise RuntimeError("Closed native room handle")
        return self.field.many(poses, goals)


class SceneRoom(FineRoom):
    @property
    def service(self):
        if getattr(self, "_closed", False):
            raise RuntimeError("Closed native room handle")
        if self._service is None:
            self._service = RoomService(self.scene, self.route_field)
        return self._service

    def close(self):
        if not getattr(self, "_closed", False):
            super().close()
            self._closed = True


def make_room(config, device, scene):
    """Make one room's partition of balanced lanes with room-local goal indices 0..4."""
    if scene not in SCENES:
        raise ValueError(f"Unknown training scene {scene!r}")
    if config.get("reward_version", POTENTIAL_REWARD_VERSION) != POTENTIAL_REWARD_VERSION:
        raise ValueError("Expected the baseline potential-based STOP reward")
    if config.get("goal_allocation", "fixed_balanced_lanes") != "fixed_balanced_lanes":
        raise ValueError("Five target tasks must be balanced within each room")
    native_slots = config.get("native_player_slots", 1)
    if type(native_slots) is not int or native_slots not in (1, 2, 4):
        raise ValueError("Expected one, two or four native Player slots")
    record = read_catalog()[scene]
    goal_ids = record["goal_pose_indices"]
    if len(goal_ids) != 5 or len(set(goal_ids)) != 5:
        raise ValueError(f"{scene}: expected five distinct goal poses")
    anchors, cardinal, field = _room_assets(scene, record)
    seed = int(config.get("seed", 351))
    rank = SCENES.index(scene)
    if rank:
        seed = int(np.random.SeedSequence([seed, rank]).generate_state(1)[0])
    room = SceneRoom(
        cardinal, device=device, lanes=config.get("lanes_per_room", 512), seed=seed,
        max_steps=config.get("max_episode_steps", 512), history_frames=config.get("history_frames", 4),
        mask_enabled=config.get("mask_enabled", True), anchor_dir=anchors, goal_pose_indices=goal_ids,
        reward_version=POTENTIAL_REWARD_VERSION, gamma=config["gamma"],
        goal_allocation="fixed_balanced_lanes",
    )
    room.route_field = field
    try:
        table_path = ASSET_ROOT / (scene + ".distances.npy")
        verify_file(table_path, record["distance_sha256"])
        room.selected_distances_sha256 = record["distance_sha256"]
        table = np.load(table_path, allow_pickle=False)
        if table.shape != (room._n_base, 5) or not np.isfinite(table).all() or np.any(table < 0):
            raise ValueError(f"{scene}: invalid selected-goal distance table")
        positions = room._anchors[::24]
        for goal, index in enumerate(goal_ids):
            target = np.broadcast_to(room._anchors[index], positions.shape)
            expected = field.many(positions, target)
            if not np.allclose(expected, table[:, goal], rtol=0, atol=1e-5):
                raise ValueError(f"{scene}: target {goal} distances disagree with the native field")
        room._base_distances = {
            (position, goal): float(distance) for (position, goal), distance in np.ndenumerate(table)
        }
        if native_slots > 1:
            from .parallel_native import SlottedRoomService
            # Bind on construction; every slot lazily opens its own native transport.
            room._service = SlottedRoomService(scene, field, native_slots)
    except BaseException:
        room.close()
        raise
    return room
