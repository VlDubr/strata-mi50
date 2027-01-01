#!/usr/bin/env python3
"""Reproduce the 128-output-token HTTP comparison from the first MI50 run to perf16e."""
from pathlib import Path
from statistics import median
import sys

RESULTS = Path(__file__).resolve().parents[1]
INITIAL = RESULTS / "20261230-mi50x4-v0247-dsv41"
PERF4 = RESULTS / "20261231-mi50x4-v0247-dsv41-perf4"
PERF15 = RESULTS / "20270101-mi50-dsv41-context15"
MODEL = "deepseek-v4.1-flash-1214-uncensored-iq2_xs"
LEVELS = (1, 2, 4, 8)
sys.path.insert(0, str(RESULTS.parents[1] / "tools"))
from mi50_context15_compare import read
from mi50_decode_compare import parse, require


def series(path, levels, repeats, tokens):
    runs = parse(path)
    require(set(runs) == {(n, i) for n in levels for i in range(repeats)}, path)
    for group in runs.values():
        require(group["model"] == MODEL, path)
        require(all(r["usage"]["completion_tokens"] == tokens for r in group["rows"]), path)
    return runs


def decode(path, warm, clients, repeats):
    before = series(warm, (clients,), 1, 16)[clients, 0]
    require(all(x["timings"]["cache_n"] == 0 for x in before["rows"]), warm)
    runs = series(path, LEVELS, repeats, 128)
    for (n, i), group in runs.items():
        # The older test warmed a single topic. Each new level then doubles the topic count.
        cached = n if i or clients == 8 else max(1, n // 2)
        for j, row in enumerate(group["rows"]):
            size = 37 if j == 4 else 36
            require(row["usage"]["prompt_tokens"] == size and
                    row["timings"]["cache_n"] == (size - 1 if j < cached else 0), (path, n, i, j))
    return runs


def delta(a, b):
    return f"{(b / a - 1) * 100:+.2f}%"


def table(title, before, after, *, warm_only=False):
    print("\n" + title)
    print("| Clients | Decode per stream, tok/s | Change | Total, tok/s | Change | "
          "Slowest first content, ms | Change | Wall time, s | Change |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in LEVELS:
        cells = [str(n)]
        for field in ("median_decode", "aggregate", "ttft_max", "wall"):
            a, b = [median(g[field] for (count, i), g in runs.items()
                           if count == n and (not warm_only or i in (1, 2)))
                    for runs in (before, after)]
            values = f"{a*1000:.1f} -> {b*1000:.1f}" if field == "ttft_max" else f"{a:.2f} -> {b:.2f}"
            cells.extend((values, delta(a, b)))
        print("| " + " | ".join(cells) + " |")
    pairs = [(r, s) for key, group in before.items() if not warm_only or key[1] in (1, 2)
             for r, s in zip(group["rows"], after[key]["rows"])]
    usage = sum(r["usage"] == s["usage"] for r, s in pairs)
    if warm_only:
        require(usage == len(pairs) == 30, "different warm cache state")
    print(f"Common rounds, equal usage {usage}/{len(pairs)}, equal answer hashes "
          f"{sum(r['sha256'] == s['sha256'] for r, s in pairs)}/{len(pairs)}")


def notebook(groups, length, label):
    require([g["model"] for g in groups] == [MODEL] * 2, label)
    rows = [g["rows"][0] for g in groups]
    require([r["usage"]["prompt_tokens"] for r in rows] == [length, length], label)
    require([r["timings"]["cache_n"] for r in rows] == [0, length - 1], label)
    rates = []
    for r, mode in zip(rows, ("real prefill", "effective warm acceptance")):
        ms = r["timings"]["prompt_ms"]
        rates.append(length * 1000 / ms)
        print(f"{label} {length} tokens, {mode} {rates[-1]:,.2f} tok/s, "
              f"prompt {ms:,.1f} ms, first content {r['ttft']:.3f} s")
    return rates


def main():
    here = Path(__file__).resolve().parent
    require((INITIAL / "bench.py").read_text(encoding="utf-8") ==
            (PERF4 / "bench.py").read_text(encoding="utf-8"), "different HTTP drivers")
    base = decode(INITIAL / "base.jsonl", INITIAL / "warm.jsonl", 1, 3)
    restart = decode(INITIAL / "control.jsonl", INITIAL / "control_warm.jsonl", 1, 3)
    current = decode(PERF15 / "p15c-decode.jsonl", PERF15 / "p15c-warm.jsonl", 8, 5)
    rerun = decode(here / "p16history-decode.jsonl", here / "p16history-warm.jsonl", 1, 3)
    latest = decode(here / "p16dhistory-decode.jsonl", here / "p16dhistory-warm.jsonl", 1, 3)
    deployed = decode(here / "p16ehistory-decode.jsonl", here / "p16ehistory-warm.jsonl", 1, 3)
    table("As found to perf16e, original procedure and three groups per level", base, deployed)
    table("perf15b to perf16e, original procedure and three groups per level", rerun, deployed)
    require(all(x["usage"] == y["usage"] and x["sha256"] == y["sha256"]
                for key in rerun for x, y in zip(rerun[key]["rows"], deployed[key]["rows"])),
            "changed short answer or cache state in perf16e")
    table("As found to perf16d, original procedure and three groups per level", base, latest)
    table("perf15b to perf16d, original procedure and three groups per level", rerun, latest)
    require(all(x["usage"] == y["usage"] and x["sha256"] == y["sha256"]
                for key in rerun for x, y in zip(rerun[key]["rows"], latest[key]["rows"])),
            "changed short answer or cache state after perf15b")
    for code in ("16d", "16e"):
        replay = series(here / f"p{code}history-long.jsonl", (1,), 2, 64)
        warm = [replay[1, i]["rows"][0]["timings"] for i in range(2)]
        require(all((r["cache_n"], r["prompt_n"]) == (3400, 1) for r in warm), f"perf{code} replays")
        print(f"perf{code}, both 3401-token requests already warm, prompt ms", [r["prompt_ms"] for r in warm])
    table("As found to perf15b, original procedure and three groups per level", base, rerun)
    print("Medians across three initial or restarted groups and five perf15b groups per level.")
    table("As found to perf15b", base, current)
    table("Original after restart to perf15b", restart, current)
    table("As found to perf15b, rounds two and three only", base, current, warm_only=True)
    matches = sum(r["sha256"] == s["sha256"] for key, g in base.items()
                  for r, s in zip(g["rows"], restart[key]["rows"]))
    print(f"Original answers matching across its own restart {matches}/45\n")

    def legacy(path, label):
        groups = series(path, (1,), 2, 64)
        return notebook([groups[1, i] for i in range(2)], 3401, label)

    old = legacy(INITIAL / "base_long.jsonl", "As found")
    notebook(read(PERF15 / "p15c", 8192, [8192], 2, 96), 8192, "perf15b, different workload")
    new = legacy(here / "p16history-long.jsonl", "perf15b, original procedure")
    print("3,401-token changes, real prefill", delta(old[0], new[0]),
          "and effective warm acceptance", delta(old[1], new[1]))


if __name__ == "__main__":
    main()
