#!/usr/bin/env python3
"""Verify the target EPYC and gfx906 trials and paired HTTP captures."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2] / "tools"))
from mi50_decode_compare import compare, parse


def require(test, name):
    if not test:
        raise ValueError(name)


def text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def rows(name):
    return [json.loads(line) for line in text(name + ".jsonl").splitlines()]


def epyc(name, reps, threads=16):
    log = text(name + ".log")
    require("EPYC 7302" in log and "DIFFERENT" not in log and "not used" not in log, name)
    stats = defaultdict(list)
    cases = defaultdict(list)
    for line in log.splitlines():
        if line.startswith("switch="):
            switch, ty = map(int, re.findall(r"\d+", line))
        if line.startswith("lane="):
            m = re.fullmatch(r"lane=(\d+) nt=(\d+) threads=" + str(threads) + r" groups=(\d+) reps=(\d+) "
                             r"split=([\d.]+) us pipeline=([\d.]+) us bit-identical", line)
            require(m, line)
            n, nt, groups, count = map(int, m.groups()[:4])
            require(groups == (17 if ty == 16 else 16) // n and count == reps, line)
            cases[ty, nt, n].append(switch)
            stats[ty, nt, n, switch].append(float(m[5 + int(switch and n > 1)]))
    require(len(cases) == 12, name)
    for ty in (16, 17):
        changes = []
        for nt in (1, 2):
            for n in (1, 2, 4):
                require(cases[ty, nt, n] == [0, 1, 1, 0, 1, 0, 0, 1], name)
                a, b = [median(stats[ty, nt, n, flag]) for flag in (0, 1)]
                changes.append(round(100 * (b/a - 1), 2))
        print(name, "type", ty, "time changes (%)", changes)


def gpu(stem):
    mailbox = text(stem + "-publish.log")
    require(mailbox.startswith("GPU") and "gfx906:" in mailbox, stem)
    samples = re.findall(r"rows=(\d) cpu=(\d) exact=64 separate=([\d.]+) fused=([\d.]+)", mailbox)
    require(len(samples) == 6 and len(set((t, c) for t, c, _, _ in samples)) == 6, stem)
    for t, c, a, b in samples:
        require((float(b) < float(a)) == (t == "1" or c == "0"), stem)
    for trial, count in (("wave", 174), ("quad", 29), ("production", 182), ("unroll", 50)):
        records = text(stem + "-" + trial + ".log").splitlines()
        require("gfx906:" in records[0] and len(records) == count + 2, trial)
        matched = {}
        for row in records[2:]:
            fmt, ne, groups, mode, us, low, high, delta, exact = row.split()
            size = (5120 if fmt == "Q3_K" else 2304) * (5 if ne == "1" else 10)
            require(exact == f"exact={size}" and 0 < float(low) <= float(us) <= float(high), row)
            key = fmt, ne, groups, mode
            require(key not in matched, row)
            matched[key] = float(us)
        if trial == "production":
            require(sum(k[3] == "production" for k in matched) == 8, "selected GPU kernels")
            for (fmt, ne, g, mode), value in matched.items():
                if mode == "production":
                    ref = matched[fmt, ne, g, "reference"]
                    print(stem, fmt, ne, g, "time change", f"{100 * (value/ref - 1):+.2f}%")
        if trial == "unroll":
            for ne, g in (("1", "5"), ("2", "7"), ("2", "9")):
                modes = [f"quad-{t}-{u}-0" for t in (128, 256) for u in (2, 4, 5)]
                ref = matched["Q3_K", ne, g, "production"]
                best, name = min((matched["Q3_K", ne, g, v], v) for v in modes)
                print(stem, ne, g, "best unrolled", name, f"{100 * (best/ref - 1):+.2f}%")


def workload():
    warm = [parse(ROOT / (tag + "-warm.jsonl")) for tag in ("p11control", "p11a")]
    require(all(set(run) == {(8, 0)} for run in warm), "warm-up coverage")
    for a, b in zip(*(run[8, 0]["rows"] for run in warm)):
        require(a["sha256"] == b["sha256"] and a["usage"] == b["usage"] and
                a["usage"]["completion_tokens"] == 16 and a["timings"]["cache_n"] == 0, "warm-up")
    for suffix, tokens, levels, repeats in (("decode", 128, (1, 2, 4, 8), 5), ("long", 256, (1, 8), 3)):
        before, after = [parse(ROOT / (tag + "-" + suffix + ".jsonl")) for tag in ("p11control", "p11a")]
        require(set(before) == {(n, i) for n in levels for i in range(repeats)}, suffix)
        require(all(r["usage"]["completion_tokens"] == tokens and r["timings"]["prompt_n"] == 1
                    for v in before.values() for r in v["rows"]), suffix)
        report = list(compare(before, after))
        for r in report:
            print(tokens, r["n"], r["checked"], "matched",
                  *[f"{k}: {r[k]['before']:.3f} -> {r[k]['after']:.3f} ({r[k]['change_pct']:+.2f}%)"
                    for k in ("median_decode", "aggregate", "ttft_max")])
    cold, repeat = rows("p11a-solo")
    a, b = [v["rows"][0] for v in (cold, repeat)]
    require(a["input_hash"] == b["input_hash"], "long prompt replay")
    for item in (a, b):
        t = item["timings"]
        n = item["usage"]["prompt_tokens"]
        require(n == t["cache_n"] + t["prompt_n"] and t["prompt_ms"] > 0, "prefill accounting")
        print(n, "prompt", t["cache_n"], "cached", t["prompt_ms"], "ms",
              round(n * 1000 / t["prompt_ms"], 2), "prompt tokens per second")
    require(a["timings"]["cache_n"] == 0 and b["timings"]["cache_n"] > 0, "prefill cache state")
    # Check each result against the same cache state. Full prefill and
    # single-row restore can give different greedy answers on this model.
    previous = ROOT.parent / "20261231-mi50x4-v0247-dsv41-perf10"
    for key, original in (("p11repeat", repeat), ("p11paired", json.loads(
            (previous / "p10-solo.jsonl").read_text(encoding="utf-8").splitlines()[1]))):
        baseline = original["rows"][0]
        replays = rows(key)
        require(len(replays) == 3, key)
        for sample in replays:
            row = sample["rows"][0]
            require(row["timings"]["cache_n"] == baseline["timings"]["cache_n"] and
                    all(row[k] == baseline[k] for k in ("input_hash", "sha256", "usage")), key)
    for key in ("p11a-solo", "p11fresh1", "p11fresh2"):
        trials = rows(key)
        require(len(trials) == (2 if key == "p11a-solo" else 3), key)
        require(not any(t["errors"] for t in trials), key)
        first, *warm = [t["rows"][0] for t in trials]
        require(first["timings"]["cache_n"] == 0 and
                all(t["timings"]["cache_n"] == first["usage"]["prompt_tokens"] - 1 and
                    t["input_hash"] == first["input_hash"] and t["sha256"] == warm[0]["sha256"]
                    for t in warm), key)
        match = first["sha256"] == warm[0]["sha256"]
        print(key, "fresh and cached hashes match", match)
        require(match == (key != "p11a-solo"), "unexpected replay result")
    for key in ("check", "smoke"):
        old = [json.loads(x) for x in (previous / f"p10-{key}.jsonl").read_text(encoding="utf-8").splitlines()]
        new = rows("p11a-" + key)
        require(len(old) == len(new) and all(len(v["rows"]) == 8 for v in old + new), key)
        require(all(a.get("mode") == b.get("mode") and
                    [(r["i"], r["sha256"]) for r in a["rows"]] == [(r["i"], r["sha256"]) for r in b["rows"]]
                    for a, b in zip(old, new)), "perf10f " + key)
    check = rows("p11a-check")[0]["rows"]
    require(len(check) == 8 and all(x["ok"] for x in check), "arithmetic")
    smoke = rows("p11a-smoke")
    require(len(smoke) == 5 and all(len(batch["rows"]) == 8 for batch in smoke) and
            all(x["ok"] for batch in smoke for x in batch["rows"]), "smoke")
    for mode in ("sampling", "penalty"):
        a, b = [[x["sha256"] for x in sorted(run["rows"], key=lambda r: r["i"])]
                for run in smoke if run["mode"] == mode]
        require(a == b, mode)
    current = json.loads(text("p11a-runtime.json"))
    require(current["loaded"] and current["health"] == "healthy" and current["restarts"] == 0 and
            current["concurrency"]["serving"] == 8 and current["sha256"] == text("p11a-digest").strip(), "runtime")
    require(current["initial_profile_sha256"] ==
            "3a760f5b1e66a390de509ec4d6e007453ad3cf99170266bd8c164f781d39aacc", "startup profile")
    require(current["model"] == "deepseek-v4.1-flash-1214-uncensored-iq2_xs" and
            current["cpipe"] == "auto" and current["f16_rows"] == "0", "runtime settings")
    require(current["environment"]["DS4_QUANT_ROWS"] == "16,17" and
            current["environment"]["DS4_MI50_DECODE"] == "3", "kernel selection")
    print("Service checks passed")


if __name__ == "__main__":
    reduction = text("p11sum-final.log")
    require("exact 384 mixed windows" in reduction and len(reduction.splitlines()) == 35, "CPU sums")
    epyc("p11single", 7, threads=1)
    epyc("p11epyc", 13)
    epyc("p11pinned", 21)
    for prefix in ("p11", "p11b"):
        gpu(prefix)
    workload()
