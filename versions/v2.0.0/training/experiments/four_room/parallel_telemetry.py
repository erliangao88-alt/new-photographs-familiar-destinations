"""Sample the trainer's actual Unity descendants, whole-board VRAM and host RAM.

Read-only observer; no changes to the observed processes or GPU configuration.
Use a fresh output prefix for each invocation. A zero exit status requires an
error-free observation with a peak equal to the requested number of Players.
"""
import argparse
import ctypes as ct
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time

import psutil


MIB = 1024**2


class NVMLMemory(ct.Structure):
    _fields_ = [("version", ct.c_uint), ("total", ct.c_ulonglong),
                ("reserved", ct.c_ulonglong), ("free", ct.c_ulonglong),
                ("used", ct.c_ulonglong)]


class Board:
    def __init__(self, index):
        library = Path(os.environ["SystemRoot"]) / "System32/nvml.dll"
        self.dll = ct.CDLL(str(library))
        self.check(self.dll.nvmlInit_v2())
        self.handle = ct.c_void_p()
        try:
            self.check(self.dll.nvmlDeviceGetHandleByIndex_v2(ct.c_uint(index), ct.byref(self.handle)))
            name = ct.create_string_buffer(256)
            self.check(self.dll.nvmlDeviceGetName(self.handle, name, ct.c_uint(len(name))))
            self.name = name.value.decode()
        except Exception:
            self.close()
            raise

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"NVML returned error {code}")

    def read(self):
        item = NVMLMemory()
        item.version = ct.sizeof(item) | (2 << 24)
        self.check(self.dll.nvmlDeviceGetMemoryInfo_v2(self.handle, ct.byref(item)))
        return {f"gpu_{name}_mib": round(getattr(item, name)/MIB, 2)
                for name in ("total", "reserved", "free", "used")}

    def close(self):
        self.dll.nvmlShutdown()


def stamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class PerformanceInfo(ct.Structure):
    _fields_ = ([("size", ct.c_uint32)] +
                [(field, ct.c_size_t) for field in (
                    "committed", "commit_limit", "peak_commit", "physical_total",
                    "physical_available", "system_cache", "kernel_total", "kernel_paged",
                    "kernel_nonpaged", "page_size")] +
                [(field, ct.c_uint32) for field in ("handles", "processes", "threads")])


def system_memory():
    info = PerformanceInfo()
    size = info.size = ct.sizeof(info)
    if not ct.windll.psapi.GetPerformanceInfo(ct.byref(info), size):
        raise ct.WinError()
    pages = {"host_total_mib": info.physical_total, "host_available_mib": info.physical_available,
             "host_committed_mib": info.committed, "host_commit_limit_mib": info.commit_limit,
             "host_commit_free_mib": info.commit_limit - info.committed}
    return {key: round(value*info.page_size/MIB,2) for key,value in pages.items()}


def player_snapshot(root):
    live = []
    for proc in root.children(recursive=True):
        try:
            if proc.name().casefold() == "ai2thor.exe" and proc.is_running():
                live.append({"pid": proc.pid, "ppid": proc.ppid(),
                             "created": proc.create_time()})
        except psutil.NoSuchProcess:
            continue
    return sorted(live, key=lambda entry: entry["pid"])


def write_summary(path, obj):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def monitor(pid, prefix, interval, seconds, gpu_index, expected_players=2):
    if expected_players < 1:
        raise ValueError("Expected a positive Player count")
    root = psutil.Process(pid)
    root_created = root.create_time()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    records = Path(str(prefix) + ".jsonl")
    summary_file = Path(str(prefix) + ".summary.json")
    if summary_file.exists():
        raise FileExistsError(summary_file)
    initial = time.monotonic()
    summary = {"trainer_pid":pid, "trainer_created":root_created, "started":stamp(),
               "sample_interval_seconds":interval, "gpu_index":gpu_index,
               "expected_player_limit":expected_players, "samples":0, "errors":0,
               "samples_at_expected":0,
               "samples_with_two":0, "samples_over_limit":0, "peak_players":0,
               "players_seen":{}, "extremes":{}, "status":"observing"}
    board = Board(gpu_index)
    summary["gpu_name"] = board.name
    try:
        with records.open("x", encoding="utf-8", buffering=1) as stream:
            while root.is_running():
                elapsed = time.monotonic()-initial
                if seconds and elapsed >= seconds:
                    break
                now = stamp()
                try:
                    players = player_snapshot(root)
                    measures = board.read()
                    measures.update(system_memory())
                except psutil.NoSuchProcess:
                    if not root.is_running():
                        break
                    raise
                except (psutil.AccessDenied, RuntimeError, OSError) as error:
                    summary["errors"] += 1
                    stream.write(json.dumps({"time":now,"error":str(error)})+"\n")
                else:
                    summary["samples"] += 1
                    n = len(players)
                    summary["samples_with_two"] += int(n==2)
                    summary["samples_at_expected"] += int(n==expected_players)
                    summary["samples_over_limit"] += int(n>expected_players)
                    if n > summary["peak_players"]:
                        summary.update(peak_players=n, peak_player_time=now,
                                       peak_player_pids=[p["pid"] for p in players])
                    for p in players:
                        ident = f'{p["pid"]}-{p["created"]}'
                        entry = summary["players_seen"].setdefault(ident,dict(p, first_seen=now))
                        entry["last_seen"] = now
                    for metric, choose in (("gpu_used_mib",max),("gpu_free_mib",min),
                                           ("host_available_mib",min), ("host_committed_mib",max),
                                           ("host_commit_free_mib",min)):
                        prev=summary["extremes"].get(metric)
                        v=measures[metric]
                        if prev is None or (v!=prev["value"] and choose(v,prev["value"])==v):
                            summary["extremes"][metric]={"value":v,"time":now}
                    stream.write(json.dumps(dict(time=now,elapsed_s=round(elapsed,3),
                                                 player_count=n,players=players,**measures))+"\n")
                write_summary(summary_file,summary)
                time.sleep(max(0.,interval-(time.monotonic()-initial-elapsed)))
    finally:
        board.close()
    passed = summary["peak_players"] == expected_players and summary["errors"] == 0
    summary.update(status="finished", ended=stamp(), duration_s=round(time.monotonic()-initial,3),
                   end_reason="trainer_exit" if not root.is_running() else "duration",
                   observed_expected_within_limit=passed,
                   observed_two_within_limit=(summary["peak_players"]==2 and summary["errors"]==0))
    write_summary(summary_file,summary)
    print(json.dumps(summary,indent=2))
    return 0 if passed else 2


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid",required=True,type=int)
    parser.add_argument("--output",required=True,type=Path,help="New prefix for .jsonl and .summary.json")
    parser.add_argument("--interval",type=float,default=1.)
    parser.add_argument("--seconds",type=float,default=0.,help="0 observes through trainer exit")
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--expected-players",type=int,default=2,
                        help="Require this peak number of simultaneous Unity descendants")
    args=parser.parse_args()
    if not math.isfinite(args.interval) or args.interval<=0 or not math.isfinite(args.seconds) or args.seconds<0:
        parser.error("Use a positive finite interval and a nonnegative finite duration")
    if args.expected_players < 1:
        parser.error("Use a positive Player count")
    raise SystemExit(monitor(args.pid,args.output,args.interval,args.seconds,args.gpu,args.expected_players))
