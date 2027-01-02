#!/usr/bin/env python3
"""Replay matched storage results, keeping cgroup and whole-device counters separate.

python3 storage.py p17a p17b --reload p17c --stop p17a p17b
The restart pass uses pass 1 (the first warm pass) of the second run as its reference.
"""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
import mi50_wear17_compare as wear  # noqa: E402


def pair(tag, kind="wear"):
    return [HERE / (tag + "-" + kind + suffix) for suffix in (".jsonl", "-io.jsonl")]


def store(tag):
    data = json.loads((HERE / (tag + "-store.json")).read_text(encoding="utf-8"))
    wear.require(data["run"] == tag and data["page_bytes"] == 4096 and
                 data["capacity"] == 8388608 and 0 <= data["held"] <= data["capacity"] and
                 min(data["written"], data["read"], data["flushed_slots"]) >= 0,
                 "invalid mflashkv totals")
    return {"store_wbytes": data["page_bytes"] * data["written"],
            "store_rbytes": data["page_bytes"] * data["read"],
            "held_pages": data["held"], "flushed_at_exit": data["flushed_slots"],
            "dedup": data.get("dedup"), "clean_cache": data.get("cache")}


def shutdown(tag):
    data = json.loads((HERE / (tag + "-stop.json")).read_text(encoding="utf-8"))
    samples = data["samples"]
    start, end = data["start"], data["end"]
    wear.require(data["run"] == tag and data["exit_code"] == 0 and end > start,
                 "not a clean shutdown")
    wear.require(len(samples) > 6 and samples[4]["ts"] < start and samples[5]["ts"] >= start
                 and samples[-1]["ts"] >= end + 1.99, "incomplete stop window")
    for x, y in zip(samples, samples[1:]):
        wear.require(x["ts"] < y["ts"] and x["wbytes"] <= y["wbytes"]
                     and x["rbytes"] <= y["rbytes"], "device counter reset")
    # Match the recorder: the last pre-stop sample, then docker stop plus a
    # two-second tail. Other activity on this NVMe contributes to the count.
    return {"run": tag, "stop_seconds": end - start,
            "span_s": samples[-1]["ts"] - samples[4]["ts"],
            "whole_nvme_wbytes": samples[-1]["wbytes"] - samples[4]["wbytes"],
            "pre_stop_wbytes": samples[4]["wbytes"] - samples[0]["wbytes"], **store(tag)}


def restart(reference, restored):
    model, group = wear.read_groups(pair(reference)[0], reference)
    data, io = pair(restored, "reload")
    runs = wear.read_jsonl(data, restored)
    items = {}
    wear.require(len(runs) == wear.GROUPS, "missing reload group")
    for subset in runs:
        k = subset["group"]
        wear.require(subset["model"] == model and subset["pass_index"] == 0 and
                     (1, k) in group and k not in items, "bad reload group")
        control = group[1, k]["rows"]
        rows = subset["rows"]
        wear.require(len(rows) == len(control) and {x["id"] for x in rows} == set(control),
                     "different reload group members")
        for x in rows:
            wear.check_row(x, restored)
            y = control[x["id"]]
            wear.require(all(x[key] == y[key] for key in ("usage", "input_hash", "sha256", "cache_n"))
                         and x["cache_n"] > 0, "unequal reload result")
        items[k] = {"rows": {x["id"]: x for x in rows}}
    rows = [x for g in items.values() for x in g["rows"].values()]
    samples = wear.read_jsonl(io, restored)
    wear.require(len(samples) >= 2 and samples[0]["ts"] <= min(x["start"] for x in rows)
                 and samples[-1]["ts"] >= max(x["end"] for x in rows), "incomplete reload time series")
    keys = ("rbytes", "wbytes", "pgmajfault")
    for x, y in zip(samples, samples[1:]):
        wear.require(0 < y["ts"] - x["ts"] <= wear.MAX_SAMPLE_GAP and all(
            0 <= x[key] <= y[key] for key in keys), "bad reload samples")
    return {"run": restored, "equal_warm": len(rows),
            "wall_s": sum(g["wall"] for g in runs), "median_ttft_s": median(x["ttft"] for x in rows),
            "cgroup": {key: samples[-1][key] - samples[0][key] for key in keys}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--reload")
    parser.add_argument("--stop", nargs="+", default=[])
    args = parser.parse_args()
    result = wear.compare(*pair(args.baseline), *pair(args.candidate))
    wear.require(result["ok"] and not result["cache_prefix_variance"]["differing_rows"],
                 "different requests, outputs, or prefix lengths")
    for tag, key in [(args.baseline, "A"), (args.candidate, "B")]:
        _, groups = wear.read_groups(pair(tag)[0], tag)
        warm = [x for (p, _), g in groups.items() if p for x in g["rows"].values()]
        full = result[key]["total"]
        print(json.dumps({"run": tag, "rows": full["counts"]["rows"], "hits": full["cache_hits"],
                          "wall_s": full["wall_total"],
                          "warm_s": sum(x["wall_total"] for x in result[key]["passes"][1:]),
                          "warm_median_ttft_s": median(x["ttft"] for x in warm),
                          "min_available": full["mem_available_min"], "cgroup": full["sampled_io"]}))
    if args.reload:
        print(json.dumps(restart(args.candidate, args.reload)))
    for tag in args.stop:
        print(json.dumps(shutdown(tag)))


if __name__ == "__main__":
    main()
