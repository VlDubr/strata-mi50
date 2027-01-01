#!/usr/bin/env python3
"""Verify the MI50 recordings and calculate the rates used in this report."""
import json
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "20270101-mi50-dsv41-decode13"
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO / "tools"))
from mi50_context_compare import CASES, comparable, compare_context, read
from mi50_decode_compare import compare, parse, require


def capture(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def smoke():
    for suite, count in (("check", 1), ("smoke", 5)):
        old = capture(BASE / f"p13a-{suite}.jsonl")
        new = capture(ROOT / f"p14b-{suite}.jsonl")
        require(len(old) == len(new) == count, suite)
        for a, b in zip(old, new):
            require(len(a["rows"]) == len(b["rows"]) == 8, suite)
            for x, y in zip(a["rows"], b["rows"]):
                require(x["ok"] and y["ok"] and x["sha256"] == y["sha256"], suite)
    print("Arithmetic and smoke tests matched 48 responses")


def rates():
    a, b = [capture(root / f"{tag}-warm.jsonl") for root, tag in ((BASE, "p13a"), (ROOT, "p14b"))]
    require(len(a) == len(b) == 1 and len(a[0]["rows"]) == len(b[0]["rows"]) == 8, "warm-up")
    for x, y in zip(a[0]["rows"], b[0]["rows"]):
        require(x["sha256"] == y["sha256"] and x["usage"] == y["usage"] and
                x["usage"]["completion_tokens"] == 16 and x["timings"]["cache_n"] == 0, "warm-up")
    short = list(compare(parse(BASE / "p13a-decode.jsonl"), parse(ROOT / "p14b-decode.jsonl")))
    require([v["n"] for v in short] == [1, 2, 4, 8] and sum(v["checked"] for v in short) == 75, "decode")
    for v in short:
        print("128 output", v["n"], "clients", *(f"{v[k]['after']:.2f}" for k in ("median_decode", "aggregate")))
    rows = [compare_context(ROOT / "p14control", ROOT / "p14b", k) for k in CASES]
    require(sum(v["matched"] for v in rows) == 51, "context samples")
    print("Depth, reused, new, last TTFT (s) before/after, replay decode before/after")
    for r in rows:
        print(r["name"], r["cached"], r["fresh"], *(f"{r[k][side]:.3f}" for k in ("last", "replay_decode")
                                                       for side in ("before", "after")))
    samples = []
    for i in range(3):
        a, b = read(ROOT / f"p14b-follow{i}", 512)
        for ref, trial in zip(read(ROOT / "p14control", 512), (a, b)):
            comparable(ref, trial, f"extra 512 pass {i}")
        reset = capture(ROOT / f"p14b-follow{i}-reset.jsonl")
        require(len(reset) == 1 and len(reset[0]["rows"]) == 8 and
                all(x["usage"]["completion_tokens"] == 16 for x in reset[0]["rows"]), i)
        samples.append(a["ttft_max"])
    print("512 extra zero-reuse requests", [round(t, 3) for t in samples], "median", round(median(samples), 3))
    for name in ("p14control", "p14b"):
        first, replay = read(ROOT / name, 16384)
        t, u = [x["rows"][0]["timings"] for x in (first, replay)]
        require((t["cache_n"], u["cache_n"]) == (0, 16383), name)
        print(name, "16K real prefill", round(16384000/t["prompt_ms"], 2),
              "effective warm acceptance", round(16384000/u["prompt_ms"], 2))
    deep = [r for r in rows if r["name"] in (40960, 49152, 57344, 65536)]
    require(all(r["fresh"] == 8704 for r in deep), "deep input length")
    for side in ("before", "after"):
        print(side, "four extensions", round(sum(r["last"][side] for r in deep), 3),
              "s, 40K to 64K change", round(100*(deep[-1]["last"][side]/deep[0]["last"][side] - 1), 2), "%")


def timing(fields):
    name, us, lo, hi, delta, exact = fields
    require(0 < float(lo) <= float(us) <= float(hi) and re.fullmatch(r"exact=[1-9]\d*", exact), fields)
    return name, float(us)


def operators():
    gains = {"Q3_K": [], "IQ2": [], "tile": [], "attention": [], "long_pick": []}
    for card in (1, 2):
        def log(stem):
            return (ROOT / f"p14-{stem}-{card}.log").read_text(encoding="utf-8").splitlines()

        index = log("index14bfinal")
        require(f"GPU{card}," in index[0] and len(index) == 112 and
                index[-1] == "guarded score=56 pick=428 split=358", card)
        timings = {}
        for line in index[1:-1]:
            op, t, n, blk, rounds, *fields = line.split()
            modes = timings.setdefault((op, int(t), int(n), int(blk)), {})
            mode, us = timing(fields)
            require(mode not in modes and int(rounds) > 0, line)
            modes[mode] = us
        require(len(timings) == 44, card)
        for (op, t, n, blk), modes in timings.items():
            require(set(modes) == ({"ref", "index14"} if op == "score" else {"ref", "index14", "long"}), modes)
            if op == "pick" and t <= 2 and n >= 16384:
                gains["long_pick"].append(100 * (1 - modes["long"] / modes["index14"]))
        for n in (4096, 16384, 32768, 65536, 262144):
            score, pick = [timings[op, 1, n, 1] for op in ("score", "pick")]
            print("GPU", card, "score + pick us", n, round(score["ref"] + pick["ref"], 2),
                  round(score["index14"] + pick["long"], 2))
        att = log("att14g")
        require(f"GPU{card}," in att[0] and len(att) == 24 and att[-1] == "exact 23 guarded cases per mode", card)
        for a, b in zip(att[1:-1:2], att[2:-1:2]):
            x, y = a.split(), b.split()
            require(x[:4] == y[:4] and x[4] == "packed8" and y[4] == "stage24" and
                    x[-1] == y[-1] == f"exact={int(x[2])*64*512}", a)
            if int(x[2]) > 16:
                gains["attention"].append(100 * (1 - timing(y[4:])[1] / timing(x[4:])[1]))
        experts = log("chunk14bfinal")
        require(len(experts) == 22 and experts[-1] == "chunk14 exact", card)
        for line in experts[:-1]:
            t, maximum, rows, ref, trial = re.fullmatch(
                r"T=(11|16|17) max=(\d+) rows=(\d+) us ref=(\S+) deployed=(\S+)", line).groups()
            key = "tile" if int(maximum) > 16 else ("Q3_K" if t == "11" else "IQ2")
            require(int(rows) >= int(maximum) and min(float(ref), float(trial)) > 0, line)
            gains[key].append(100 * (1 - float(trial) / float(ref)))
    for k, v in gains.items():
        print(k, len(v), "time reduction %, min/median/max", *(round(fn(v), 2) for fn in (min, median, max)))


def runtime():
    prev = json.loads((BASE / "p13a-runtime.json").read_bytes())
    now = json.loads((ROOT / "p14b-runtime.json").read_bytes())
    env = dict(prev["environment"], DS4_MI50_PROMPT14="3", DS4_MI50_INDEX14="1",
               DS4_MI50_LONG_TOPK="1", DS4_MI50_ATTN_PROMPT="1")
    require(now["environment"] == env, "unexpected environment")
    require(now["image"] == prev["image"].replace("perf13a", "perf14b"), "image")
    for k in ("model", "concurrency", "cpipe", "initial_profile_sha256", "f16_rows"):
        require(now[k] == prev[k], k)
    require(now["loaded"] and now["health"] == "healthy" and now["restarts"] == 0, "health")
    require((ROOT / "p14b-build.log").read_text().splitlines()[-1] ==
            now["sha256"] + "  b-p14b/strata-dsv41", "binary digest")


if __name__ == "__main__":
    operators()
    smoke()
    rates()
    runtime()
