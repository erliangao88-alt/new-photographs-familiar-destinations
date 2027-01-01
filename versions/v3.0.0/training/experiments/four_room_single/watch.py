"""Read committed single-frame rounds using the existing detailed viewer."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail", type=int, default=1)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--run-directory", type=Path)
    args = parser.parse_args()
    if min(args.tail, args.window) < 1:
        parser.error("tail and window must be positive")
    sys.path.insert(0, str(ROOT.parent / "four_room"))
    import watch as viewer
    from watch_rooms import GOAL_NAMES

    viewer.ROOT = ROOT
    for change in json.loads((ROOT / "replacements.json").read_bytes()):
        GOAL_NAMES[change["label"]] = change["zh"]
    print("【单帧导航】当前观测 1 张 + 目标图 1 张 | 四个房间并行 | 共 20 个目标", flush=True)
    try:
        viewer.watch(args)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
