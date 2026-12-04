"""Length-framed JSON headers and RGB bytes on private subprocess pipes."""

import json
import math
import struct


_PREFIX = struct.Struct("<II")
MAX_HEADER = 65536
MAX_BODY = 32 * 1024 * 1024
LOCOBOT_BUILD = "ithor_locobot_v2"


def canonical_profile(name):
    if name == "vacuum":
        return "vacuum_static"
    if name not in {"locobot", "vacuum_static", "vacuum_dynamic", "stock"}:
        raise ValueError(f"Unknown THOR agent profile {name!r}")
    return name


def check_locobot_geometry(geometry):
    """Check the live controller and camera used for the fixed-layout navigation task."""
    if (not isinstance(geometry, dict) or geometry.get("agentMode") != "locobot" or
            geometry.get("profile") != "locobot" or geometry.get("controllerType") != "LocobotFPSAgentController"):
        raise ValueError(f"Player did not initialize the native LoCoBot: {geometry}")
    expected = {"radius": 0.175, "height": 0.9, "centerY": -0.45, "cameraLocalY": -0.0312,
                "cameraHeightFromCapsuleBottom": 0.8688, "fieldOfView": 90,
                "gridSize": 0.25, "rotateStepDegrees": 90}
    flags = {"fixedLayout": True, "applyActionNoise": False, "snapToGrid": False,
             "postProcessingEnabled": False}
    if (any(type(geometry.get(k)) not in (int, float) or not math.isclose(geometry[k], v, abs_tol=0.001)
            for k, v in expected.items()) or any(geometry.get(k) is not v for k, v in flags.items())):
        raise ValueError(f"Unexpected LoCoBot geometry or navigation settings: {geometry}")


def read_exact(stream, size):
    result = bytearray()
    while len(result) < size:
        chunk = stream.read(size - len(result))
        if not chunk:
            raise EOFError("Pipe closed before a complete message was received.")
        result.extend(chunk)
    return bytes(result)


def read_message(stream):
    header_size, body_size = _PREFIX.unpack(read_exact(stream, _PREFIX.size))
    if not 0 < header_size <= MAX_HEADER or body_size > MAX_BODY:
        raise ValueError(f"Invalid message lengths: header={header_size}, body={body_size}")
    header = json.loads(read_exact(stream, header_size).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Message header must be a JSON object.")
    return header, read_exact(stream, body_size)


def write_message(stream, header, body=b""):
    raw = json.dumps(header, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_HEADER or len(body) > MAX_BODY:
        raise ValueError("Message is larger than the protocol limit.")
    stream.write(_PREFIX.pack(len(raw), len(body)))
    stream.write(raw)
    stream.write(body)
    stream.flush()

