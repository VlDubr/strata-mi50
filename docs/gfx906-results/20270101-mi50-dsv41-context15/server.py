#!/usr/bin/env python3
"""Verify the MI50 recordings and calculate the rates used in this report."""
import json
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "20270101-mi50-dsv41-context14"
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO / "tools"))
from mi50_context15 import BASE as FIRST, DEPTHS, MEASURE
from mi50_context15_compare import compare_long, read
from mi50_decode_compare import compare, parse, require


def capture(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def smoke():
    for suite, count in (("check", 1), ("smoke", 5)):
        old = capture(BASE / f"p14b-{suite}.jsonl")
        new = capture(ROOT / f"p15c-{suite}.jsonl")
        require(len(old) == len(new) == count, suite)
        for a, b in zip(old, new):
            require(len(a["rows"]) == len(b["rows"]) == 8, suite)
            for x, y in zip(a["rows"], b["rows"]):
                require(x["ok"] and y["ok"] and x["sha256"] == y["sha256"], suite)
    print("Arithmetic and smoke tests matched 48 responses")


def rejected():
    trial = list(compare_long(ROOT / "p15control", ROOT / "p15b", candidate_tail=32))
    require(all(v["matched"] == (v["checked"] if v["case"] == "equal" else 0)
                for v in trial), "short tail did not reproduce the recorded comparison")
    mismatches = sum(v["checked"] - v["matched"] for v in trial)
    require(mismatches == 30, "short tail output count")
    print("Rejected 32-token tail, changed", mismatches, "of 33 responses")


def rates():
    a, b = [capture(root / f"{tag}-warm.jsonl") for root, tag in ((BASE, "p14b"), (ROOT, "p15c"))]
    require(len(a) == len(b) == 1 and len(a[0]["rows"]) == len(b[0]["rows"]) == 8, "warm-up")
    for x, y in zip(a[0]["rows"], b[0]["rows"]):
        require(x["sha256"] == y["sha256"] and x["usage"] == y["usage"] and
                x["usage"]["completion_tokens"] == 16 and x["timings"]["cache_n"] == 0, "warm-up")
    short = list(compare(parse(BASE / "p14b-decode.jsonl"), parse(ROOT / "p15c-decode.jsonl")))
    require([v["n"] for v in short] == [1, 2, 4, 8] and sum(v["checked"] for v in short) == 75, "decode")
    for v in short:
        print("128 output", v["n"], "clients", {key: tuple(round(x, 2) for x in v[key].values())
                                              for key in ("median_decode", "aggregate", "ttft_max")})
    fresh, replay = read(ROOT / "p15c", 8192, [8192], 2, 96)
    require(fresh["prompt_tokens"] == 8192 and replay["prompt_tokens"] == 1, "8K cache counts")
    for label, item in (("fresh", fresh), ("warm", replay)):
        print(label, "8K", round(8192000 / item["rows"][0]["timings"]["prompt_ms"], 2))
    for n in DEPTHS:
        main = n in MEASURE
        groups = read(ROOT / "p15control", n, [n], 4 if main else 1, 96 if main or n == FIRST else 16)
        fresh = 1 if n == FIRST else n - DEPTHS[DEPTHS.index(n) - 1] + 512
        require(groups[0]["prompt_tokens"] == fresh, n)
    for n in MEASURE:
        k = DEPTHS[DEPTHS.index(n) - 2]
        a, b = [read(ROOT / name, k, [k], 1, 16)[0]["rows"][0] for name in ("p15control", "p15c")]
        require(a["input_hash"] == b["input_hash"] and b["timings"]["prompt_n"] == 1, "anchor")
    summary = list(compare_long(ROOT / "p15control", ROOT / "p15c"))
    for v in summary:
        print(v["case"], v.get("size", 3), "matched", v["matched"], "/", v["checked"], "fresh", v.get("fresh"),
              {k: (round(d["before"], 3), round(d["after"], 3), round(d["change_pct"], 2))
               for k, d in v.items() if isinstance(d, dict)})
    require(sum(v["matched"] for v in summary) == 33, "response comparison")
    for tag in ("p15control", "p15c"):
        rounds = capture(ROOT / f"{tag}-concurrent.jsonl")[1:]
        rates = [median(r["decode"] for r in g["rows"]) for g in rounds]
        print(tag, "3 clients median decode", round(median(rates), 3),
              "wall", round(median(g["wall"] for g in rounds), 3))


def timing(fields):
    name, us, lo, hi, delta, exact = fields
    require(0 < float(lo) <= float(us) <= float(hi) and re.fullmatch(r"exact=[1-9]\d*", exact), fields)
    return name, float(us)


def operators():
    gains = {}
    for card in (1, 2):
        lines = (ROOT / f"p15-index15final-{card}.log").read_text().splitlines()
        require(f"GPU{card}," in lines[0] and len(lines) == 122 and
                lines[-1] == "guarded score=47 pick=58 split=68", card)
        for a, b in zip(lines[1:-1:2], lines[2:-1:2]):
            x, y = a.split(), b.split()
            require(x[:5] == y[:5] and x[-1] == y[-1] and int(x[4]) > 0, (a, b))
            name, original = timing(x[5:])
            trial, optimized = timing(y[5:])
            require(trial == "index15" and name == ("index14" if x[0] == "score" else "index14b"), x)
            if int(x[2]) >= 65536:
                gains.setdefault((x[0], "decode" if int(x[1]) <= 2 else "prefill"), []).append(
                    100 * (1 - optimized / original))
    for k, data in gains.items():
        print(*k, len(data), "time reduction %, min/median/max", *(round(fn(data), 2) for fn in (min, median, max)))
    data = (ROOT / "p15drainbrun.log").read_text()
    trials = re.findall(r"threads=16 ready=3 n=369 cpu_us=\S+ reply_us=([\d.]+)->([\d.]+) profile\+rows exact", data)
    require(len(trials) == 3 and data.count("profile+rows exact") == 6 and data.endswith("rc=0\n"), "drain probe")
    print("Three ready stages, median reply us", *(median(map(float, s)) for s in zip(*trials)))


def tokenization():
    lines = (ROOT / "p15tokensrun.log").read_text().splitlines()
    require(len(lines) == 15 and lines[6] == lines[13] == "direct matches" and lines[-1] == "rc=0", "encoder")
    for a, b in zip(lines[2:6], lines[9:13]):
        require(a.split()[2:8] == b.split()[2:8], "different token IDs")
    print("Three repeated encodes, s", *(median(float(x.split()[1]) for x in group)
                                           for group in (lines[10:13], lines[3:6])))


def counters():
    lines = (ROOT / "p15c-counters.log").read_text().splitlines()
    checks = [line for line in lines if line.startswith("ds4 index15 check")]
    require(len(checks) == 6 and all("validated=1" in line and "mismatch=0 disabled=0" in line
                                    for line in checks), "score verification")
    for phase in ("prefill", "decode"):
        hits = [tuple(map(int, re.search(r"fast=(\d+) fallback=(\d+)", line).groups()))
                for line in checks if f"phase={phase} " in line]
        require(len(hits) == 3, phase)
        require(all(f > 0 and b == 0 for f, b in hits), "recorded fast path coverage")
        print(phase, "sampled keys on exact dot path", sum(t[0] for t in hits), "of", sum(map(sum, hits)))
    transfers = [re.search(r"H2D=(\d+) hits=(\d+) fills=(\d+)", line).groups()
                 for line in lines if line.startswith("ds4 flow15 sample=")]
    fences = [re.findall(r"(\d+)/(\d+)", line) for line in lines if line.startswith("ds4 ring fences,")]
    require(len(transfers) == len(fences) == 24 and all(len(f) == 4 for f in fences), "fence samples")
    print("H2D bytes, hits, fills", *(sum(map(int, v)) for v in zip(*transfers)))
    for k, pairs in zip(("free_wait", "fill_record", "free_record", "fill_wait"), zip(*fences)):
        actual, total = [sum(map(int, v)) for v in zip(*pairs)]
        require(0 <= actual <= total and total > 0, k)
        print(k, actual, "of", total, "eliminated %", round(100 * (1 - actual / total), 2))
    phases = [(int(x), int(y)) for line in lines
              for x, y in re.findall(r"^ds4 flow15 sample=(\d+) device=(\d+) ", line)]
    require(sorted(phases) == [(i, dev) for i in range(1, 7) for dev in range(4)], "per-GPU samples")
    drain = [int(l.split("=")[-1]) for l in lines if l.startswith("ds4 drain15 resident replies=")]
    require(drain == [1, 128, 1024], "resident replies")
    print("Drain milestones", drain)


def runtime():
    prev = json.loads((BASE / "p14b-runtime.json").read_bytes())
    now = json.loads((ROOT / "p15c-runtime.json").read_bytes())
    env = dict(prev["environment"], DS4_MI50_INDEX15="1", DS4_MI50_INDEX15_CHECK="1",
               DS4_MI50_INDEX_SLAB="1", DS4_MI50_FLOW15="1", DS4_MI50_FLOW15_CHECK="1",
               DS4_MI50_DRAIN15="1")
    tokenizer = "1c60108f2367a8dae5c4a43b790ed95a9622c04b6f4cf17d07db597fafdb91ba"
    require(now["tokenizer_sha256"] == tokenizer, "deployed tokenizer")
    require(tokenizer + "  /opt/strata/terminal/tools/strata_tokenizer.py" in
            (ROOT / "p15bbuild.log").read_text(), "image tokenizer")
    require(now["environment"] == env, "unexpected environment")
    require("DS4_MI50_APPEND15" not in env, "rejected tail enabled")
    accepted = (ROOT / "p15caccept.log").read_text().splitlines()[-1].split()
    require(accepted[1:] == ["accepted", now["image"], now["sha256"],
                            "c7e761feb01badaf960d0e3432bd616699cddf0a3bd1e64e54504ec11f663a39", "0"],
            "launcher or engine digest")
    require(now["image"] == prev["image"].replace("perf14b", "perf15b"), "image")
    for k in ("model", "concurrency", "cpipe", "initial_profile_sha256", "f16_rows"):
        require(now[k] == prev[k], k)
    require(now["loaded"] and now["health"] == "healthy" and now["restarts"] == 0, "health")
    require((ROOT / "p15a-build.log").read_text().splitlines()[-1] ==
            now["sha256"] + "  b-p15a/strata-dsv41", "binary digest")


if __name__ == "__main__":
    operators()
    tokenization()
    rejected()
    smoke()
    rates()
    counters()
    runtime()
