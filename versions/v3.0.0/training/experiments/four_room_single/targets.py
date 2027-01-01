"""Resolve the single-frame goal set and qualify it using native room assets."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import json

from experiments.four_room import build_catalog as builder

ROOT = Path(__file__).resolve().parent


def targets():
    selected = {scene: list(items) for scene, items in builder.TARGETS.items()}
    changes = json.loads((ROOT / "replacements.json").read_bytes())
    seen = set()
    for change in changes:
        scene, index = change["scene"], change["local_goal"]
        if (scene, index) in seen or selected[scene][index][0] != change["previous"]:
            raise ValueError("Duplicate replacement or invalid baseline goal")
        seen.add((scene, index))
        selected[scene][index] = (change["pose"], change["label"])
    for scene, items in selected.items():
        if len(set(i for i, _ in items)) != 5:
            raise ValueError(f"Expected five unique targets for {scene}")
    return selected


def main():
    catalog = targets()
    with ExitStack() as stack:
        for key, value in (("ASSETS", ROOT / "assets"), ("REVIEW", ROOT / "asset_audit"),
                           ("TARGETS", catalog)):
            stack.enter_context(patch.object(builder, key, value))
        builder.main()
    print(json.dumps(catalog, ensure_ascii=False))


if __name__ == "__main__":
    main()
