#!/usr/bin/env python3
"""Replay the three-wave HTTP benchmark from December 30 on later MI50 runs."""
import argparse
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / "20270101-mi50-dsv41-cold16"
sys.path.insert(0, str(CONTROL))
from history import INITIAL, decode, series, table, require


def counts(run):
    return [r["usage"] for key in sorted(run) for r in run[key]["rows"]]


def load(root, tag):
    return decode(root / (tag + "-decode.jsonl"), root / (tag + "-warm.jsonl"), 1, 3)


def replay(root, tag):
    pair = series(root / (tag + "-long.jsonl"), (1,), 2, 64)
    rows = [pair[1, i]["rows"][0] for i in range(2)]
    for i, row in enumerate(rows):
        t = row["timings"]
        n, fresh, cached = row["usage"]["prompt_tokens"], t["prompt_n"], t["cache_n"]
        require(n == 3401 and cached + fresh == n and t["prompt_ms"] > 0, tag)
        require(cached == row["usage"]["prompt_tokens_details"]["cached_tokens"], tag)
        require(cached == 3400 or (not i and not cached), tag)
        mode = "effective acceptance" if cached else "real prefill"
        rate = n * 1000 / t["prompt_ms"]
        print(f"{tag} request {i + 1}, {fresh} new and {cached} reused, {mode} "
              f"{rate:,.2f} tok/s, prompt {t['prompt_ms']:.3f} ms, first content {row['ttft']:.4f} s")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--root", type=Path, default=HERE)
    args = parser.parse_args()
    base = decode(INITIAL / "base.jsonl", INITIAL / "warm.jsonl", 1, 3)
    restart = decode(INITIAL / "control.jsonl", INITIAL / "control_warm.jsonl", 1, 3)
    earlier = load(CONTROL, "p16ehistory")
    reference = replay(CONTROL, "p16ehistory")
    for tag in args.tags:
        require(re.fullmatch("p17[a-z0-9]+", tag), "expected a perf17 label")
        now = load(args.root, tag + "history")
        require(counts(now) == counts(base) == counts(earlier) == counts(restart),
                f"{tag} changed token or reuse counts")
        for label, control in [("First run", base), ("Initial after a restart", restart), ("perf16e", earlier)]:
            table(f"{label} to {tag}, three waves per client count", control, now)
        current = replay(args.root, tag + "history")
        same = sum(a["sha256"] == b["sha256"] for a, b in zip(current, reference))
        print("Notebook responses matching perf16e", same, "of 2")


if __name__ == "__main__":
    main()
