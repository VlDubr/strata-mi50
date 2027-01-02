#!/usr/bin/env python3
"""Verify cold mixed traffic and print one JSON report per suite and run.

python3 mixed.py
python3 mixed.py p17a p17b p17c p17d
python3 mixed.py --suite stress p17b p17c
python3 mixed.py --root /path/to/res17 --suite mix p17a p17b

The 131072 mix and small suites use p16e as reference. Stress uses p17a.
Timings are seconds. Side TTFTs follow case order, not completion order.
Targets identify the workload. Actual at_read positions can change with
prefill chunk size. Compare them before attributing a latency difference
to scheduling. No chunk size is inferred from the recorded positions.
"""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
COLD16 = HERE.parent / "20270101-mi50-dsv41-cold16"
SUFFIX = {"mix": "mix-131072.jsonl", "stress": "stress-65536.jsonl", "small": "-small.jsonl"}
# Each pair gives a requested prefill position and the number of side requests.
GROUPS = {"mix": [(32768, 1), (98304, 1)], "stress": [(13108, 2), (26215, 4), (39322, 8)]}
IDENTITY = ("prompt_tokens", "completion_tokens", "input_hash", "sha256", "correct")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_row(row):
    name = row["case"]
    require(type(row["cache_n"]) is int and row["cache_n"] == 0, f"{name}: cache hit or invalid cache_n")
    require(row["finish"] == "stop" and type(row["correct"]) is bool, f"{name}: invalid outcome")
    for key in ("prompt_tokens", "completion_tokens"):
        require(type(row[key]) is int and row[key] > 0, f"{name}: invalid {key}")
    for key in ("input_hash", "sha256"):
        require(re.fullmatch("[0-9a-f]{64}", row[key]), f"{name}: invalid {key}")
    require(0 < row["ttft"] <= row["seconds"] and math.isfinite(row["seconds"]), f"{name}: bad timing")


def load(path, suite):
    try:
        # These JSONL artifacts each contain exactly one complete suite.
        data = json.loads(path.read_text(encoding="utf-8"))
        stress = suite == "stress"
        require(data["suite"] == ("sidestress17" if stress else "quality16"), "unexpected suite")
        require(re.fullmatch("[0-9a-f]{64}", data["model_sha256"]), "invalid model hash")
        primary = [data["long"]] if stress else data["rows"]
        side = [] if suite == "small" else data["side_requests"]
        rows = primary + side
        by_case = {row["case"]: row for row in rows}
        require(len(by_case) == len(rows), "duplicate case")
        for row in rows:
            verify_row(row)

        # The quality16 counter excludes side requests. sidestress17 counts all rows.
        counted = rows if stress else primary
        require(data["total"] == len(counted) and data["correct"] == sum(r["correct"] for r in counted),
                "incorrect suite totals")
        if suite == "small":
            require(len(rows) == 15, "expected 15 small cases")
            return data["model_sha256"], by_case, []

        size = 65536 if stress else 131072
        require(len(primary) == 1 and primary[0]["case"] == "retrieval" and all(r["correct"] for r in rows),
                "failed retrieval or side request")
        long = primary[0]
        require(long["prompt_tokens"] == size and long["correct_positions"] == len(long["expected_codes"]) == 3
                and long["received_codes"] == long["expected_codes"], "retrieval size or codes differ")
        if stress:
            require(data["size"] == size and len(data["bursts"]) == len(GROUPS[suite]), "bad stress shape")

        groups = []
        first, previous = 1, 0
        for i, (target, n) in enumerate(GROUPS[suite]):
            names = [f"side{j}" for j in range(first, first+n)]
            batch = [by_case[name] for name in names]
            pos = batch[0]["at_read"]
            require(type(pos) is int and previous < pos < size and target <= pos, f"{names}: invalid at_read")
            for r in batch:
                require(r["target"] == target and r["at_read"] == pos and r["finished_before_long"] is True,
                        f"{r['case']}: inconsistent position or unfinished request")
                if stress:
                    require(r["burst"] == i, f"{r['case']}: wrong burst")
            times = [r["ttft"] for r in batch]
            if stress:
                burst = data["bursts"][i]
                require(burst["burst"] == i and sorted(burst["cases"]) == sorted(names)
                        and burst["n"] == burst["correct"] == n and burst["finished_before_long"] is True
                        and burst["target"] == target and burst["at_read"] == pos
                        and burst["ttft_max"] == max(times), f"burst {i}: inconsistent summary")
            groups.append(dict(burst=i, n=n, target=target, at_read=pos, ttft=dict(zip(names, times)),
                               median_ttft=round(median(times), 5), max_ttft=max(times)))
            first += n
            previous = pos
        require(len(side) == first-1, "unexpected side request count")
        return data["model_sha256"], by_case, groups
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def compare(suite, tag, ref, trial):
    model, rows, groups = trial
    ref_model, ref_rows, ref_groups = ref
    require(model == ref_model and rows.keys() == ref_rows.keys(), f"{tag} {suite}: model or cases changed")
    for name, row in rows.items():
        fields = IDENTITY + (("expected_codes",) if name == "retrieval" else ())
        for key in fields:
            require(row[key] == ref_rows[name][key], f"{tag} {suite} {name}: changed {key}")
    out = dict(suite=suite, tag=tag, matched=len(rows), cache_n=0,
               correct=sum(r["correct"] for r in rows.values()), failed=sorted(k for k in rows if not rows[k]["correct"]))
    if suite == "small":
        out["median_ttft"] = round(median(r["ttft"] for r in rows.values()), 5)
    else:
        out["long_ttft"] = rows["retrieval"]["ttft"]
        out["groups"] = groups
        for group, before in zip(groups, ref_groups):
            group["reference_at_read"] = before["at_read"]
            group["same_position"] = group["at_read"] == before["at_read"]
        if not all(g["same_position"] for g in groups):
            out["warning"] = "Same targets, different observed prefill positions. TTFTs are not position-matched."
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--cold16", type=Path, default=COLD16)
    parser.add_argument("--suite", choices=SUFFIX, action="append")
    parser.add_argument("tags", nargs="*", default=["p17a", "p17b"])
    opts = parser.parse_args()
    try:
        for suite in opts.suite or SUFFIX:
            suffix = SUFFIX[suite]
            reference = "p17a" if suite == "stress" else "p16e"
            path = opts.root / ("p17a"+suffix) if suite == "stress" else opts.cold16 / (
                "p16equal-small.jsonl" if suite == "small" else "p16emix-131072.jsonl")
            ref = load(path, suite)
            for tag in dict.fromkeys([reference, *opts.tags]):
                trial = ref if tag == reference else load(opts.root / (tag+suffix), suite)
                result = compare(suite, tag, ref, trial)
                print(json.dumps(dict(reference=reference, **result), allow_nan=False))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
