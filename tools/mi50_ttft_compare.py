#!/usr/bin/env python3
"""Compare matched mi50_stream_overlap.py runs, including optional stress cases.

    python3 tools/mi50_ttft_compare.py before.jsonl after.jsonl [--stress old.jsonl new.jsonl]

Each pair is baseline -> candidate. TTFT and duration use the request's
send time. Decode covers the first through last visible content events.
Positive TTFT changes mean a longer wait. Positive rate changes mean faster generation.
Retention is the lowest candidate / baseline decode rate across ongoing
streams. A value below 100% identifies a slowdown even if the group sped up.
"""
import argparse
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(paths):
    runs = {}
    for path in paths:
        with Path(path).open(encoding="utf-8-sig") as src:
            for line in src:
                if not line.strip():
                    continue
                run = json.loads(line)
                case = run["case"]
                require(case not in runs, f"{path} duplicates {case}")
                require(not run["errors"] and run["mode"] == "parallel", f"{path} failed {case}")
                runs[case] = run
    require(runs, "No cases")
    return runs


def check_row(row, label):
    usage, timing, t = row["usage"], row["timings"], row["event_s"]
    require(timing["cache_n"] == usage["prompt_tokens_details"]["cached_tokens"] == 0
            and timing["prompt_n"] == usage["prompt_tokens"], f"{label} cached or inconsistent input")
    require(row["input_hash"] and row["sha256"] and row["finish"] == "length"
            and usage["completion_tokens"] > 1, f"{label} incomplete output")
    require(2 <= len(t) == row["events"] and 0 < t[0] == row["ttft"] < t[-1] <= row["seconds"]
            and math.isfinite(row["seconds"]) and row["start"] >= 0
            and math.isclose(row["end"] - row["start"], row["seconds"], abs_tol=1e-6),
            f"{label} invalid event times")
    gaps = [b-a for a, b in zip(t, t[1:])]
    rate = (usage["completion_tokens"] - 1) / (t[-1] - t[0])
    require(min(gaps) >= 0 and math.isclose(max(gaps), row["max_gap"])
            and math.isclose(rate, row["decode"]), f"{label} inconsistent stream metrics")


def compare(before, after):
    require(before.keys() == after.keys(), f"Unpaired cases {sorted(before.keys() ^ after.keys())}")
    lines, retention = [], []
    for case, ref in before.items():
        test = after[case]
        readers = 2 if case == "two_reads" else 1
        require(ref["model"] == test["model"] and ref["n"] == test["n"] > readers,
                f"{case} different model or group size")
        for run in (ref, test):
            require(len(run["rows"]) == run["n"]
                    and math.isclose(run["wall"], max(r["end"] for r in run["rows"]), abs_tol=1e-6),
                    f"{case} incomplete group")
        lines.append(f"{case}  wall {ref['wall']:.3f} -> {test['wall']:.3f} s")
        for i, (a, b) in enumerate(zip(ref["rows"], test["rows"])):
            label = f"{case} row {i}"
            require(a["i"] == b["i"] == i, f"{label} unexpected row order")
            for field in ("input_hash", "sha256", "usage", "kind", "after_events"):
                require(a[field] == b[field], f"{label} different {field}")
            check_row(a, label + " baseline")
            check_row(b, label + " candidate")
            rate_change = b["decode"] / a["decode"]
            detail = (f"  duration {a['seconds']:.3f} -> {b['seconds']:.3f} s"
                      f"  {a['decode']:.2f} -> {b['decode']:.2f} tok/s ({100*(rate_change-1):+.2f}%)"
                      f"  max gap {a['max_gap']*1000:.1f} -> {b['max_gap']*1000:.1f} ms")
            if i < readers:
                delta = b["ttft"] - a["ttft"]
                lines.append(f"  prompt {i}  TTFT {a['ttft']:.3f} -> {b['ttft']:.3f} s ({delta:+.3f} s){detail}")
            else:
                for run, row in ((ref, a), (test, b)):
                    for prompt in run["rows"][:readers]:
                        trigger = prompt["after_events"]
                        times = row["event_s"]
                        if trigger:
                            require(0 < trigger < len(times) and row["start"] + times[trigger-1]
                                    <= prompt["start"] < row["start"] + times[-1], f"{label} no late overlap")
                retention.append((100 * rate_change, label))
                lines.append(f"  reply {i}{detail}")
    worst, label = min(retention)
    lines.append(f"Lowest decode retention {worst:.2f}% on {label}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--stress", nargs=2, metavar=("OLD", "NEW"))
    args = parser.parse_args()
    try:
        paths = [[args.baseline], [args.candidate]]
        if args.stress:
            for group, extra in zip(paths, args.stress):
                group.append(extra)
        print(compare(load(paths[0]), load(paths[1])))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
