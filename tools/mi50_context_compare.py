#!/usr/bin/env python3
"""Compare matched MI50 notebook runs. Never pool fresh, extended and replay requests."""
from argparse import ArgumentParser
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median

if __package__:
    from .mi50_context14 import EXTENSIONS
    from .mi50_decode_compare import require
else:
    from mi50_context14 import EXTENSIONS
    from mi50_decode_compare import require


CASES = (512, 2048, 4096, 8192, "4096pair", 16384, *EXTENSIONS)
REPEATED = (512, 2048, 4096, 8192, "4096pair", 16384, 32768, 65536)


def read(prefix, name, warm=False):
    key = f"{prefix}-{'warm' if warm else ''}{name}"
    groups = [json.loads(line) for line in Path(key + ".jsonl").read_bytes().splitlines()]
    require(len(groups) == (3 if warm else 2), f"missing samples {key}")
    size, clients = (4096, 2) if name == "4096pair" else (name, 1)
    first = "followup" if size in EXTENSIONS else "context"
    for idx, group in enumerate(groups):
        phase = "replay" if warm or idx else first
        require(group["case"] == phase and group["mode"] == "parallel" and not group["errors"], key)
        rows = group["rows"]
        require(group["n"] == clients and [r["i"] for r in rows] == list(range(clients)), key)
        count = 0
        for row in rows:
            usage, t = row["usage"], row["timings"]
            require(row["finish"] == "length" and usage["completion_tokens"] == t["predicted_n"] == 96, key)
            require(usage["prompt_tokens"] == size and t["cache_n"] + t["prompt_n"] == size and
                    usage["prompt_tokens_details"]["cached_tokens"] == t["cache_n"], key)
            cached = t["cache_n"]
            if phase == "followup":
                prior = 16384 if size == 32768 else size - 8192
                require(0 < cached <= prior and prior - cached <= 768, f"invalid prefix {key}")
            else:
                require(cached == (size - 1 if phase == "replay" else 0), f"invalid cache state {key}")
            count += t["prompt_n"]
            require(0 <= row["start"] < row["start"] + row["ttft"] < row["end"] and
                    isclose(row["end"] - row["start"], row["seconds"]) and
                    all(isfinite(x) and x > 0 for x in (t["prompt_ms"], row["decode"], row["end"])), key)
            require(all(re.fullmatch("[0-9a-f]{64}", row[f]) for f in ("input_hash", "sha256")), key)
        require(count == group["prompt_tokens"] and group["total"] == 96 * clients and
                isclose(group["wall"], max(r["end"] for r in rows)) and
                isclose(group["aggregate"], group["total"] / group["wall"]) and
                isclose(group["median_decode"], median(r["decode"] for r in rows)) and
                isclose(group["ttft_max"], max(r["ttft"] for r in rows)), key)
    return groups


def comparable(a, b, label):
    require(a["model"] == b["model"] and a["case"] == b["case"] and a["n"] == b["n"], label)
    for x, y in zip(a["rows"], b["rows"]):
        for field in ("input_hash", "usage", "sha256"):
            require(x[field] == y[field], f"{label} client {x['i']} different {field}")


def compare_context(control, trial, name):
    runs = []
    for prefix in (control, trial):
        a, b = read(prefix, name)
        require([r["input_hash"] for r in a["rows"]] == [r["input_hash"] for r in b["rows"]], name)
        replays = read(prefix, name, True) if name in REPEATED else []
        for g in replays:
            comparable(b, g, f"{prefix} {name} repeated request")
        runs.append([a, b, *replays])
    for x, y in zip(*runs):
        comparable(x, y, f"{name} {x['case']}")

    def metric(fn):
        left, right = map(fn, runs)
        return dict(before=left, after=right, change_pct=100 * (right / left - 1))

    return dict(name=name, clients=runs[0][0]["n"], matched=len(runs[0]) * runs[0][0]["n"],
                cached=runs[0][0]["rows"][0]["timings"]["cache_n"],
                fresh=runs[0][0]["prompt_tokens"], phase=runs[0][0]["case"],
                first=metric(lambda g: min(r["ttft"] for r in g[0]["rows"])),
                last=metric(lambda g: g[0]["ttft_max"]),
                prompt_ms=metric(lambda g: max(r["timings"]["prompt_ms"] for r in g[0]["rows"])),
                initial_decode=metric(lambda g: g[0]["median_decode"]),
                replay_ttft=metric(lambda g: median(a["ttft_max"] for a in g[2:] or g[1:])),
                replay_decode=metric(lambda g: median(a["median_decode"] for a in g[2:] or g[1:])),
                replay_total=metric(lambda g: median(a["aggregate"] for a in g[2:] or g[1:])))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    for case in CASES:
        print(json.dumps(compare_context(args.control, args.candidate, case)))
