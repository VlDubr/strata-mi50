#!/usr/bin/env python3
"""Replay one MI50 startup per log. Run python -B startup.py p17d p17e.

Intervals end at the named marker. delta_ms excludes the preceding marker's
scan, but includes inline probes (especially cpu_snapshot to cpu_read_begin).
The wall total includes scans up to, not including, first_request. The last
interval can include idle time and slot verification. Retained bytes describe
RAM contents, not SSD reads. Process and cgroup counters overlap. Null means
unmeasured. The isolated reread ceiling assumes accurate mincore, no external
cache changes and one mandatory read per initially cold payload byte.
"""
import argparse
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PHASES = ("model_begin pack_open dense_ready gpu_begin gpu_join cpu_budget cpu_snapshot "
          "cpu_read_begin cpu_read_join cpu_pin_end expert_ready shadow_begin shadow_end "
          "model_ready first_request").split()
CPU = "gpu_begin gpu_join cpu_budget cpu_pin_end expert_ready shadow_end model_ready first_request".split()
GPU = ["gpu_begin", "gpu_join", "model_ready"]
JOBS = ["cpu_snapshot", "cpu_pre_read"]
EXTRA = {
    "experts": ("ds4: 4719 routed", r"ds4: 4719 routed experts on the CPU lane \(53\.9 GB\): "
                r"4719 copied into RAM \(1 NUMA parts\), the rest in place in the model's files; (\d+) threads"),
    "retained": ("ds4 slots: retained", r"ds4 slots: retained (\d+) verified snapshot\(s\), (\d+) bytes in RAM at startup"),
    "load17c": ("ds4 load17c", r"ds4 load17c prefix=(\d+) total=(\d+) hint_bytes=(\d+) keep_bytes=(\d+)"),
    "pipe17": ("ds4 slots: startup checksum", r"ds4 slots: startup checksum pipe17 (enabled|serial fallback)"),
    "thp17": ("ds4 thp17", r"ds4 thp17 (post_load disable=-?\d+ errno=\d+|inherited=\d+ unchanged|"
              r"(?:get|set) failed errno=\d+|prctl unavailable in build headers|skipped: requires gfx906 and fully copied DS4 experts)"),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def parse(path):
    info, marks, lanes, clocks = {}, {}, {}, []
    with path.open(encoding="utf-8") as source:
        for i, line in enumerate(source, 1):
            line = line.strip()
            where = f"{path.name}:{i}"
            if not line.startswith("ds4 loadphases17 "):
                for key, (prefix, pattern) in EXTRA.items():
                    if line.startswith(prefix):
                        match = re.fullmatch(pattern, line)
                        require(match and key not in info, f"{where}: invalid or duplicate {key}")
                        info[key] = match[1] if key in ("pipe17", "thp17") else list(map(int, match.groups()))
                continue
            fields = {}
            for token in line.split()[2:]:
                k, sep, v = token.partition("=")
                require(sep and k not in fields, f"{where}: bad counter")
                fields[k] = v if k in ("phase", "lane") else float(v) if k.endswith("_ms") or k == "ms" else int(v)
            name, lane = fields.pop("phase", None), fields.pop("lane", None)
            if name is None:
                require("settings" not in info and set(fields) == {"load17", "mode", "cache", "mmap_experts"},
                        f"{where}: bad settings")
                info["settings"] = fields
            elif lane:
                require((name, lane) not in lanes, f"{where}: duplicate snapshot")
                lanes[name, lane] = fields
            else:
                mark = marks.setdefault(name, {})
                require(fields and not (fields.keys() & mark.keys()), f"{where}: duplicate marker fields")
                mark.update(fields)
                if "ms" in fields:
                    clocks.append(name)
    return info, marks, lanes, clocks


def residency(lanes, mode, marks, hint):
    expected = {"cpu_all": CPU, "gpu_all": GPU}
    if mode == 2:
        expected["copy_jobs"] = JOBS
    require(set(lanes) == {(p, k) for k in expected for p in expected[k]}, "incomplete mincore series")
    for d in lanes.values():
        require(set(d) == set("payload resident unknown full ranges lost gained".split()) and
                min(d.values()) >= 0 and not d["unknown"] and d["resident"] <= d["payload"] and
                d["full"] <= d["ranges"] and d["payload"] > 0, "bad mincore coverage")
    for cpu in (True, False):
        group = {(d["payload"], d["ranges"]) for (_, k), d in lanes.items() if (k != "gpu_all") == cpu}
        require(len(group) == 1 and next(iter(group))[1] == (4719 if cpu else 10641)*3, "different expert coverage")
    initial = lanes["gpu_begin", "cpu_all"], lanes["gpu_begin", "gpu_all"]
    if hint:
        require(hint["hint_bytes"] + hint["keep_bytes"] == initial[0]["payload"], "load17c payload mismatch")
    cold = sum(d["payload"] - d["resident"] for d in initial)
    excess = marks["gpu_join"]["proc_delta"] + marks["cpu_read_join"]["proc_delta"] - cold
    out = {"initial_cold_bytes": cold, "reread_upper_if_isolated": excess if excess >= 0 else None,
           "check_permissions": any(d.get("nonowner_fds", 0) for d in marks.values()),
           "cpu_resident": {p: lanes[p, "cpu_all"]["resident"] for p in CPU},
           "gpu_resident": {p: lanes[p, "gpu_all"]["resident"] for p in GPU}}
    if mode == 2:
        before, jit = (lanes[p, "copy_jobs"] for p in JOBS)
        require(jit["lost"] <= before["resident"] and jit["gained"] <= before["payload"] - before["resident"]
                and jit["resident"] == before["resident"] - jit["lost"] + jit["gained"], "bad mincore transitions")
        out["cpu_before_copy"] = {k: jit[k] for k in ("resident", "lost", "gained")}
    return out


def report(root, tag):
    info, marks, lanes, clocks = parse(root / (tag + "-counters.log"))
    require(info or marks, f"{tag}: no startup counters")
    if "experts" in info:
        require(info["experts"][0] > 0, "missing CPU workers")
        info["experts"] = {"copied": 4719, "threads": info["experts"][0]}
    if "retained" in info:
        require(bool(info["retained"][0]) == bool(info["retained"][1]), "bad retained count")
        info["retained"] = dict(zip(("snapshots", "bytes"), info["retained"]))
    if "load17c" in info:
        n, total, hint, keep = info["load17c"]
        require(n <= total == 4719 and bool(n) == bool(hint) and keep >= 32 << 30, "bad load17c prefix")
        info["load17c"] = dict(prefix=n, total=total, hint_bytes=hint, keep_bytes=keep)
    out = {"tag": tag, **info, "phases": None, "mincore": None}
    if not marks and not lanes and "settings" not in info:
        return out
    mode = info["settings"]["mode"]
    settings = info["settings"]
    require(mode in (1, 2) and settings["load17"] in (0, 1) and settings["cache"] in (0, 1) and
            settings["mmap_experts"] in (-1, 0), "bad probe settings")
    if "load17c" in info:
        require(settings["load17"] == 1 and not settings["cache"] and settings["mmap_experts"] == 0,
                "load17c needs a full CPU copy")
    require(clocks == [p for p in PHASES if mode == 2 or p != "cpu_snapshot"] and set(marks) == set(clocks),
            f"{tag}: incomplete or unordered phases")
    prev, intervals = None, {}
    for p in clocks:
        d = marks[p]
        require(all(math.isfinite(d[k]) for k in ("ms", "delta_ms", "scan_ms")), f"{p}: invalid time")
        if "file" in d:
            require(-1 <= d["shmem"] <= d["file"] and d["anon"] >= -1, f"{p}: bad memory counters")
        require(min(d["ms"], d["scan_ms"], d["delta_ms"], d["proc_r"]) >= 0 and d["cg_resolved"] in (0, 1),
                f"{p}: missing time or process reads")
        for k in ("proc", "cg"):
            now = d[k+"_r"]
            old = prev[k+"_r"] if prev else -1
            diff = now-old if min(now, old) >= 0 else -1
            require(now >= -1 and (old < 0 or now < 0 or now >= old) and d[k+"_delta"] == diff, f"{p}: bad {k} reads")
        if prev:
            require(abs(d["ms"]-prev["ms"]-prev["scan_ms"]-d["delta_ms"]) < .03, f"{p}: clock mismatch")
            intervals[p] = [d["proc_delta"], d["delta_ms"]]
        prev = d
    first, last = marks[clocks[0]], marks[clocks[-1]]
    cg = all(d["cg_resolved"] and d["cg_r"] >= 0 for d in marks.values())
    out["phases"] = {"proc_bytes": last["proc_r"]-first["proc_r"], "cg_bytes": last["cg_r"]-first["cg_r"] if cg else None,
                     "wall_ms": round(last["ms"]-first["ms"], 2),
                     "included_scan_ms": round(sum(marks[p]["scan_ms"] for p in clocks[:-1]), 2),
                     "intervals_proc_bytes_delta_ms": intervals}
    if all(last.get(k, -1) >= 0 for k in ("anon", "file", "shmem")):
        out["first_request_mem"] = {"anon": last["anon"], "shmem": last["shmem"],
                                    "file_ex_shmem": last["file"] - last["shmem"]}
    if lanes or mode == 2 or any("mincore_check_permissions" in d for d in marks.values()):
        out["mincore"] = residency(lanes, mode, marks, info.get("load17c"))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    for tag in args.tags:
        try:
            print(json.dumps(report(args.root, tag), allow_nan=False))
        except (KeyError, ValueError, OSError) as exc:
            parser.error(f"{tag}: {exc}")
