#!/usr/bin/env python3
"""Compare matched MI50 wear17 runs and their sampled cgroup I/O records.

    python3 tools/mi50_wear17_compare.py A.jsonl A-io.jsonl B.jsonl B-io.jsonl

Both row files must hold 3 passes of 24 prompt IDs in groups of 8, with a
cold first pass and greedy 8-token answers. Rows are paired by pass and ID,
so the order of rows in a group can differ. Cache prefix size may vary
between the runs; it is reported, not rejected. Model, input hashes, usage,
row shape and timings are verified. Answer hash differences are listed in
the JSON report and make the exit code 1. Malformed input, a bad pair or
bad I/O samples make the exit code 2 and print no report.

The sampled I/O deltas are observed cumulative cgroup counter changes, not
physical SSD writes. Delayed writeback can cross pass boundaries, so I/O
deltas cover the full sampled window only. Per-pass memory minima use the
samples inside each pass. The report holds no prompt or answer text.
"""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

PASSES = 3
GROUPS = 3
IDS = 24
GROUP_SIZE = 8
MAX_TOKENS = 8
MIN_PROMPT = 1024
TARGETS = (1152, 1280, 1408)
MAX_SAMPLE_GAP = 0.5
ROW_KEYS = ("id", "start", "end", "ttft", "seconds", "decode", "finish", "cache_n",
            "usage", "timings", "input_hash", "sha256")
GROUP_KEYS = ("model", "pass_index", "group", "ids", "n", "wall", "total",
              "aggregate", "median_decode", "ttft_max", "rows")
IO_KEYS = ("ts", "rbytes", "wbytes", "pgmajfault", "MemAvailable", "SwapFree")
IO_NOTE = ("sampled cumulative cgroup counter deltas, not physical SSD writes; "
           "delayed writeback can cross pass boundaries, so I/O is reported for the full window only")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def no_constant(value):
    raise ValueError(f"invalid constant {value}")


def finite_tree(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite_tree(item) for item in value.values())
    if isinstance(value, list):
        return all(finite_tree(item) for item in value)
    return True


def read_jsonl(path, label):
    try:
        raw = Path(path).read_bytes()
    except OSError:
        raise ValueError(f"{label}: cannot read file") from None
    lines = raw.splitlines()
    require(lines, f"{label}: empty file")
    items = []
    for number, line in enumerate(lines, 1):
        try:
            item = json.loads(line, parse_constant=no_constant)
        except (ValueError, UnicodeDecodeError):
            raise ValueError(f"{label}: invalid JSON on line {number}") from None
        require(isinstance(item, dict), f"{label}: line {number} is not an object")
        require(finite_tree(item), f"{label}: non-finite number on line {number}")
        items.append(item)
    return items


def check_row(row, where):
    require(isinstance(row, dict) and set(row) == set(ROW_KEYS), f"{where}: invalid row shape")
    rid = row["id"]
    require(is_int(rid) and 0 <= rid < IDS, f"{where}: invalid row ID")
    where = f"{where} row {rid}"
    require(row["finish"] == "length", f"{where}: incomplete generation")

    usage = row["usage"]
    require(isinstance(usage, dict) and is_int(usage.get("prompt_tokens"))
            and is_int(usage.get("completion_tokens")), f"{where}: invalid usage")
    details = usage.get("prompt_tokens_details")
    require(isinstance(details, dict) and is_int(details.get("cached_tokens")),
            f"{where}: invalid usage details")
    prompt = usage["prompt_tokens"]
    completion = usage["completion_tokens"]
    cached = details["cached_tokens"]
    require(prompt >= MIN_PROMPT and prompt in TARGETS, f"{where}: invalid prompt length")
    require(completion == MAX_TOKENS, f"{where}: invalid completion length")

    timing = row["timings"]
    require(isinstance(timing, dict)
            and all(is_int(timing.get(k)) for k in ("cache_n", "prompt_n", "predicted_n")),
            f"{where}: invalid timings shape")
    require(timing["predicted_n"] == completion, f"{where}: incomplete generation")
    require(is_int(row["cache_n"]) and 0 <= cached < prompt and row["cache_n"] == cached
            and timing["cache_n"] == cached and timing["prompt_n"] == prompt - cached,
            f"{where}: invalid cache or token counts")

    start, end, ttft, seconds, decode = (
        row[k] for k in ("start", "end", "ttft", "seconds", "decode"))
    require(all(is_number(x) for x in (start, end, ttft, seconds, decode))
            and start >= 0 and 0 < ttft < seconds and decode > 0
            and start + ttft < end and math.isclose(end - start, seconds),
            f"{where}: invalid timing values")
    for key in ("input_hash", "sha256"):
        require(isinstance(row[key], str) and re.fullmatch("[0-9a-f]{64}", row[key]),
                f"{where}: invalid {key}")
    return row


def read_groups(path, label):
    raw = read_jsonl(path, label)
    require(len(raw) == PASSES * GROUPS, f"{label}: expected 9 groups")
    model, groups = None, {}
    for line, group in enumerate(raw, 1):
        require(set(group) == set(GROUP_KEYS), f"{label}: invalid group shape on line {line}")
        name = group["model"]
        require(isinstance(name, str) and name, f"{label}: invalid model on line {line}")
        if model is None:
            model = name
        require(name == model, f"{label}: mixed models on line {line}")
        p, k = group["pass_index"], group["group"]
        require(is_int(p) and is_int(k) and 0 <= p < PASSES and 0 <= k < GROUPS,
                f"{label}: invalid pass or group index on line {line}")
        key = (p, k)
        require(key not in groups, f"{label}: duplicate group {key}")
        ids = group["ids"]
        require(isinstance(ids, list) and len(ids) == GROUP_SIZE and all(is_int(x) for x in ids)
                and len(set(ids)) == len(ids) and all(0 <= x < IDS for x in ids),
                f"{label}: invalid IDs for group {key}")
        rows = group["rows"]
        require(is_int(group["n"]) and group["n"] == GROUP_SIZE
                and isinstance(rows, list) and len(rows) == GROUP_SIZE,
                f"{label}: invalid group size {key}")
        by_id = {}
        for row in rows:
            check_row(row, f"{label} group {key}")
            require(row["id"] in ids and row["id"] not in by_id,
                    f"{label}: row IDs do not match group {key}")
            by_id[row["id"]] = row
        require(set(by_id) == set(ids), f"{label}: missing rows in group {key}")

        wall = group["wall"]
        require(is_number(wall) and wall > 0, f"{label}: invalid wall for group {key}")
        starts = [row["start"] for row in by_id.values()]
        ends = [row["end"] for row in by_id.values()]
        require(math.isclose(wall, max(ends) - min(starts)), f"{label}: inconsistent wall for group {key}")
        total = group["total"]
        require(is_int(total) and total == sum(row["usage"]["completion_tokens"] for row in by_id.values())
                and total == GROUP_SIZE * MAX_TOKENS, f"{label}: invalid total for group {key}")
        aggregate = group["aggregate"]
        require(is_number(aggregate) and math.isclose(aggregate, total / wall),
                f"{label}: invalid aggregate for group {key}")
        median_decode = group["median_decode"]
        require(is_number(median_decode)
                and math.isclose(median_decode, median(row["decode"] for row in by_id.values())),
                f"{label}: invalid median decode for group {key}")
        ttft_max = group["ttft_max"]
        require(is_number(ttft_max) and math.isclose(ttft_max, max(row["ttft"] for row in by_id.values())),
                f"{label}: invalid maximum ttft for group {key}")
        groups[key] = dict(model=model, pass_index=p, group=k, ids=list(ids), wall=wall,
                           rows=by_id)

    require(set(groups) == {(p, k) for p in range(PASSES) for k in range(GROUPS)},
            f"{label}: missing pass or group")
    partition = None
    for p in range(PASSES):
        covered = []
        for k in range(GROUPS):
            covered.extend(groups[p, k]["ids"])
        require(sorted(covered) == list(range(IDS)), f"{label}: pass {p} does not cover IDs 0..{IDS - 1}")
        groups_now = tuple(tuple(sorted(groups[p, k]["ids"])) for k in range(GROUPS))
        if partition is None:
            partition = groups_now
        require(groups_now == partition, f"{label}: passes use different ID groups")

    for k in range(GROUPS):
        for row in groups[0, k]["rows"].values():
            require(row["cache_n"] == 0
                    and row["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                    and row["timings"]["prompt_n"] == row["usage"]["prompt_tokens"],
                    f"{label}: first pass is not cold")
    seen = {}
    for p in range(PASSES):
        for k in range(GROUPS):
            for pid, row in groups[p, k]["rows"].items():
                sig = (row["input_hash"], row["usage"]["prompt_tokens"])
                if pid in seen:
                    require(seen[pid] == sig, f"{label}: input changed across passes for ID {pid}")
                else:
                    seen[pid] = sig
    return model, groups


def read_io(path, label, groups):
    raw = read_jsonl(path, label)
    require(len(raw) >= 2, f"{label}: need at least two samples")
    rows = [row for group in groups.values() for row in group["rows"].values()]
    first_start = min(row["start"] for row in rows)
    last_end = max(row["end"] for row in rows)
    samples = []
    for number, item in enumerate(raw, 1):
        require(all(key in item for key in IO_KEYS), f"{label}: sample {number} missing fields")
        ts = item["ts"]
        require(is_number(ts), f"{label}: invalid ts at sample {number}")
        sample = {"ts": ts}
        for key in IO_KEYS[1:]:
            value = item[key]
            require(is_number(value) and value >= 0, f"{label}: invalid {key} at sample {number}")
            sample[key] = value
        if samples:
            prev = samples[-1]
            require(ts > prev["ts"], f"{label}: timestamps not increasing at sample {number}")
            for key in ("rbytes", "wbytes", "pgmajfault"):
                require(sample[key] >= prev[key], f"{label}: {key} decreased at sample {number}")
        samples.append(sample)
    require(samples[0]["ts"] <= first_start, f"{label}: no sample before the first group")
    require(samples[-1]["ts"] >= last_end, f"{label}: no sample after the last group")
    gaps = [b["ts"] - a["ts"] for a, b in zip(samples, samples[1:])]
    require(max(gaps) <= MAX_SAMPLE_GAP, f"{label}: sampling gap too large")
    for p in range(PASSES):
        rows = [row for k in range(GROUPS) for row in groups[p, k]["rows"].values()]
        start = min(row["start"] for row in rows)
        end = max(row["end"] for row in rows)
        require(any(start <= sample["ts"] <= end for sample in samples),
                f"{label}: no sample during pass {p}")
    return samples


def summarize(model, groups, samples):
    passes = []
    for p in range(PASSES):
        rows = [row for k in range(GROUPS) for row in groups[p, k]["rows"].values()]
        caches = [row["cache_n"] for row in rows]
        start = min(row["start"] for row in rows)
        end = max(row["end"] for row in rows)
        window = [sample for sample in samples if start <= sample["ts"] <= end]
        passes.append({
            "pass": p,
            "counts": {"rows": len(rows), "groups": GROUPS, "io_samples": len(window)},
            "cache_hits": sum(value > 0 for value in caches),
            "cache_prefix": {"min": min(caches), "max": max(caches), "median": median(caches)},
            "ttft_median": median(row["ttft"] for row in rows),
            "ttft_max": max(row["ttft"] for row in rows),
            "wall_total": sum(groups[p, k]["wall"] for k in range(GROUPS)),
            "mem_available_min": min(sample["MemAvailable"] for sample in window),
            "swap_free_min": min(sample["SwapFree"] for sample in window),
        })
    rows = [row for group in groups.values() for row in group["rows"].values()]
    caches = [row["cache_n"] for row in rows]
    gaps = [b["ts"] - a["ts"] for a, b in zip(samples, samples[1:])]
    total = {
        "counts": {"passes": PASSES, "groups": len(groups), "rows": len(rows),
                   "io_samples": len(samples)},
        "cache_hits": sum(value > 0 for value in caches),
        "cache_prefix": {"min": min(caches), "max": max(caches), "median": median(caches)},
        "ttft_median": median(row["ttft"] for row in rows),
        "ttft_max": max(row["ttft"] for row in rows),
        "wall_total": sum(group["wall"] for group in groups.values()),
        "mem_available_min": min(sample["MemAvailable"] for sample in samples),
        "swap_free_min": min(sample["SwapFree"] for sample in samples),
        "sampled_io": {
            "samples": len(samples),
            "first_ts": samples[0]["ts"],
            "last_ts": samples[-1]["ts"],
            "span": samples[-1]["ts"] - samples[0]["ts"],
            "max_gap": max(gaps),
            "rbytes": samples[-1]["rbytes"] - samples[0]["rbytes"],
            "wbytes": samples[-1]["wbytes"] - samples[0]["wbytes"],
            "pgmajfault": samples[-1]["pgmajfault"] - samples[0]["pgmajfault"],
        },
    }
    return {"model": model, "passes": passes, "total": total}


def usage_extra(usage):
    other = {k: v for k, v in usage.items()
             if k not in ("prompt_tokens", "completion_tokens", "prompt_tokens_details")}
    details = {k: v for k, v in usage["prompt_tokens_details"].items() if k != "cached_tokens"}
    return {"other": other, "details": details}


def change(a, b):
    return {"A": a, "B": b, "delta": b - a,
            "change_pct": None if a == 0 and b != 0 else (0.0 if a == 0 else 100.0 * (b / a - 1))}


def compare(control_path, control_io, candidate_path, candidate_io):
    model_a, groups_a = read_groups(control_path, "A")
    samples_a = read_io(control_io, "A-io", groups_a)
    model_b, groups_b = read_groups(candidate_path, "B")
    samples_b = read_io(candidate_io, "B-io", groups_b)
    a = summarize(model_a, groups_a, samples_a)
    b = summarize(model_b, groups_b, samples_b)

    mismatches, cache_diffs = [], []
    if model_a != model_b:
        mismatches.append({"field": "model", "A": model_a, "B": model_b})
    for p in range(PASSES):
        for k in range(GROUPS):
            if sorted(groups_a[p, k]["ids"]) != sorted(groups_b[p, k]["ids"]):
                mismatches.append({"field": "ids", "pass": p, "group": k,
                                   "A": sorted(groups_a[p, k]["ids"]),
                                   "B": sorted(groups_b[p, k]["ids"])})
        rows_a = {pid: row for k in range(GROUPS) for pid, row in groups_a[p, k]["rows"].items()}
        rows_b = {pid: row for k in range(GROUPS) for pid, row in groups_b[p, k]["rows"].items()}
        for pid in range(IDS):
            x, y = rows_a[pid], rows_b[pid]
            if x["cache_n"] != y["cache_n"]:
                cache_diffs.append({"pass": p, "id": pid, "A": x["cache_n"], "B": y["cache_n"]})
            if x["input_hash"] != y["input_hash"]:
                mismatches.append({"field": "input_hash", "pass": p, "id": pid,
                                   "A": x["input_hash"], "B": y["input_hash"]})
            for field in ("prompt_tokens", "completion_tokens"):
                if x["usage"][field] != y["usage"][field]:
                    mismatches.append({"field": field, "pass": p, "id": pid,
                                       "A": x["usage"][field], "B": y["usage"][field]})
            if usage_extra(x["usage"]) != usage_extra(y["usage"]):
                mismatches.append({"field": "usage", "pass": p, "id": pid,
                                   "A": usage_extra(x["usage"]), "B": usage_extra(y["usage"])})
            if x["sha256"] != y["sha256"]:
                mismatches.append({"field": "sha256", "pass": p, "id": pid,
                                   "A": x["sha256"], "B": y["sha256"]})

    pass_changes = []
    for pa, pb in zip(a["passes"], b["passes"]):
        item = {"pass": pa["pass"]}
        for name in ("ttft_median", "ttft_max", "wall_total", "mem_available_min",
                     "swap_free_min", "cache_hits"):
            item[name] = change(pa[name], pb[name])
        pass_changes.append(item)
    total_changes = {name: change(a["total"][name], b["total"][name]) for name in
                     ("ttft_median", "ttft_max", "wall_total", "mem_available_min",
                      "swap_free_min", "cache_hits")}
    for name in ("rbytes", "wbytes", "pgmajfault"):
        total_changes[name] = change(a["total"]["sampled_io"][name],
                                     b["total"]["sampled_io"][name])
    return {
        "ok": not mismatches,
        "mismatches": mismatches,
        "cache_prefix_variance": {
            "differing_rows": len(cache_diffs),
            "max_abs_delta": max((abs(item["B"] - item["A"]) for item in cache_diffs), default=0),
            "differences": cache_diffs,
        },
        "io_note": IO_NOTE,
        "A": a,
        "B": b,
        "changes": {"passes": pass_changes, "total": total_changes},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("control", type=Path)
    parser.add_argument("control_io", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("candidate_io", type=Path)
    args = parser.parse_args(argv)
    try:
        report = compare(args.control, args.control_io, args.candidate, args.candidate_io)
        text = json.dumps(report, allow_nan=False)
    except (ValueError, KeyError, TypeError, OverflowError) as err:
        parser.error(str(err))
    print(text)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
