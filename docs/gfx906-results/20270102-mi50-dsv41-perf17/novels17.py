#!/usr/bin/env python3
"""Compare novel retrievals with the corresponding ordinary cold notebook runs.

Run python3 novels17.py p17j p17k for both lengths or add --size 131072.
Use --json for unrounded measurements and engine sample bounds. See novels17.md.
"""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import re
import sys

from engram17 import (AuditError, DEFAULT_WORKERS, MIB, check, delta, digest,
                      load_profiles, monitor, number, profile_workers, read,
                      resolve_profile, snapshot)
from overview import COLD, HERE, read_cold
from mi50_engram_long17 import LIMIT, SIZES, STARTS, TASK, note


@contextmanager
def context(label):
    try:
        yield
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        # Keep malformed raw input and request content out of diagnostics.
        reason = str(exc) if isinstance(exc, AuditError) else type(exc).__name__
        if isinstance(exc, FileNotFoundError):
            reason = "missing " + Path(exc.filename).name
        raise AuditError(f"{label} — {reason}") from None


def integer(x):
    return type(x) is int


def one(path):
    records = read(path)
    check(len(records) == 1, "expected one record")
    return records[0]


def thermal(data, n, seconds):
    peak, pauses = data["peak"], data["pauses"]
    check(integer(data["size"]) and data["size"] == n and len(peak) == 3 and
          all(number(t) and 0 < t < limit for t, limit in zip(peak, (90, 99, 93))),
          "GPU readings or size")
    # Sanity check the sensor units. The harness starts cooling at 69000 mC.
    nvme = data["nvme_peak_mc"]
    check(number(nvme) and 1000 <= nvme <= 125000 and number(data["nvme_read_mib"])
          and data["nvme_read_mib"] >= 0, "NVMe readings")
    check(isinstance(pauses, list) and all(number(d) and d > 0 for d in pauses)
          and number(data["seconds"]) and data["seconds"] + .00005 >= seconds
          and sum(pauses) < data["seconds"], "thermal duration")
    return dict(peak_c=peak, nvme_peak_mc=nvme, device_read_mib=data["nvme_read_mib"],
                harness_s=data["seconds"], pause_s=sum(pauses), pause_count=len(pauses))


def rebuild(a, n):
    """Check all prompt bytes without a tokenizer. The header padding is unlogged."""
    count, pad, prefix = a["notes"], a["padding"], a["prefix_set"]
    check(all(integer(v) for v in (count, pad, prefix, a["seed"], a["count_calls"]))
          and a["seed"] == 41 and 0 <= prefix < 10 and 128 <= count <= n//4
          and 1 <= pad <= 132 and 6 <= a["count_calls"] <= 16, "generator settings")
    rng = random.Random(digest(json.dumps(["long17", a["seed"], n])))
    code = str(rng.randrange(10000000, 100000000))
    lines = [note(rng, index) for index in range(count)]
    lines.insert(count//2, f"The dispatch code is {code}.")
    body = "\n".join([*lines, "Marks:" + " x"*pad, TASK])
    check(a["body_hash"] == digest(body), "body hash")
    word = STARTS[SIZES.index(n)][prefix]
    for extra in sorted(range(11), key=lambda x: abs(x-5)):
        prompt = word + " log" + " x"*extra + ". " + TASK + "\n" + body
        if digest(json.dumps([dict(role="user", content=prompt)])) == a["input_hash"]:
            return digest(code), extra
    raise AuditError("header or input hash")


def validate(a, c, n, workers=DEFAULT_WORKERS):
    check(a["valid"] is True and a["case"] == "long" and
          all(integer(x) and x == 0 for x in (a["step"], c["step"], a["cache_n"], c["cache_n"]))
          and integer(a["prompt_n"]) and a["prompt_n"] == n, "cold prompt or step")
    length = a["completion_tokens"]
    check(integer(length) and 1 <= length <= LIMIT and a["finish"] == c["finish"] and
          (a["finish"] == "stop" or (a["finish"] == "length" and length == LIMIT)), "completion")
    check(a["input_hash"] == c["input_hash"] and a["sha256"] == c["sha256"] and
          re.fullmatch("[a-f0-9]{64}", a["sha256"]), "client hashes")
    check(all(number(a[k]) and a[k] > 0 for k in ("ttft", "seconds", "prompt_ms", "prefill_tps"))
          and a["ttft"] <= a["seconds"] and a["prompt_ms"]/1000 <= a["seconds"] + .00005
          and math.isclose(a["prefill_tps"], 1000*n/a["prompt_ms"], rel_tol=1e-12), "client timings")
    expected, extra = rebuild(a, n)
    exact = a["sha256"] == expected
    check(c["correct"] is exact and a["correct"] is (exact and a["finish"] == "stop"),
          "incorrect retrieval flag")
    before, after = c["before"], c["after"]
    snapshot(before, workers)
    snapshot(after, workers)
    io = delta(before, after)
    check(a["seconds"] <= io["seconds"] + .00011 and
          io["worker_read_bytes"] <= io["process_read_bytes"] and
          io["worker_write_bytes"] <= io["process_write_bytes"], "process or counter interval")
    if "before_ms" in c or "after_ms" in c:
        lo, hi = c["before_ms"], c["after_ms"]
        check(integer(lo) and integer(hi) and 0 < lo < hi and
              a["seconds"] - .001 <= (hi-lo)/1000 <= io["seconds"] + .00111,
              "monotonic interval")
    return dict(case="novel", prompt_tokens=n, engram_workers=workers, prefix_set=a["prefix_set"], seed=a["seed"],
                header_padding=extra, body_hash=a["body_hash"], input_hash=a["input_hash"],
                answer=a["sha256"], expected_answer=expected, correct=a["correct"], finish=a["finish"],
                output_tokens=length, ttft_s=a["ttft"], request_s=a["seconds"],
                prompt_ms=a["prompt_ms"], prefill_tps=1000*n/a["prompt_ms"], io=io,
                reads_per_prompt_token=io["worker_reads"]/n)


def notebook(root, tag, n):
    stem = f"{tag}-{n}"
    # read_cold checks the client and group timings, usage and model input length.
    ordinary = read_cold(root / tag, n)
    ref = read_cold(COLD, n)
    check(all(ordinary[k] == ref[k] for k in ("model", "input_hash", "answer")),
          "ordinary workload or answer differs from perf16e")
    row, = one(root / (stem + ".jsonl"))["rows"]
    check(row["usage"]["total_tokens"] == n+96, "ordinary token total")
    # Both server fields are rounded to tenths. Compare their rounding intervals.
    ms = ordinary["prompt_ms"]
    rounded = row["timings"]["prompt_per_second"]
    check(number(rounded) and rounded-.05 <= 1000*n/(ms-.05)
          and rounded+.05 >= 1000*n/(ms+.05), "ordinary rounded prefill")
    sensors = thermal(read(root / (stem + "-thermal.json")), n, row["seconds"])
    return dict(case="ordinary", prompt_tokens=n, input_hash=ordinary["input_hash"],
                answer=ordinary["answer"], output_tokens=96, request_s=row["seconds"],
                ttft_s=ordinary["ttft"], prompt_ms=ms, prefill_tps=1000*n/ms, thermal=sensors)

FIELDS = "t_ms rows hits dup reads cached cap wait_us io_us bad".split()


def counters(path):
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8-sig") as src:
        for line_no, line in enumerate(src, 1):
            if "ds4 egcache17 " not in line:
                continue
            fields = line.partition("ds4 egcache17 ")[2].split()
            check(len(fields) == len(FIELDS) and
                  all(re.fullmatch(k + "=[0-9]+", word) for k, word in zip(FIELDS, fields)),
                  f"engine schema at line {line_no}")
            r = {k: int(w.split("=")[1]) for k, w in zip(FIELDS, fields)}
            r["line"] = line_no
            r["resident"] = r["hits"]-r["dup"]
            check(r["rows"] == r["hits"] + r["reads"] and r["resident"] >= 0
                  and r["cached"] <= r["cap"] and r["bad"] == 0, f"engine totals at line {line_no}")
            if out:
                previous = out[-1]
                check(previous["cap"] == r["cap"] and
                      all(previous[k] <= r[k] for k in FIELDS + ["resident"]),
                      f"engine reset at line {line_no}")
            out.append(r)
    return out


def interior(records, lower, upper, clock=None):
    """Report only the delta between two interior counter samples."""
    if not records:
        return None
    check(0 <= lower <= upper, "read bounds")
    if clock:
        low_ms, high_ms = clock
        points = [r for r in records if low_ms < r["t_ms"] < high_ms]
        check(all(lower <= r["reads"] <= upper for r in points), "engine and worker clocks disagree")
        check(all(low_ms <= r["t_ms"] <= high_ms for r in records if lower < r["reads"] < upper),
              "engine log does not match request")
    else:
        points = [r for r in records if lower < r["reads"] < upper]
    result = dict(selection="monotonic_ms" if clock else "strict_reads",
                  samples=len(points), read_bounds=[lower, upper], clock_bounds=clock)
    if len(points) < 2:
        return result
    a, b = points[0], points[-1]
    d = {k: b[k]-a[k] for k in FIELDS + ["resident"]}
    if d["rows"] == 0:
        return result
    result.update(first=a, last=b, rows=d["rows"], reads=d["reads"], ram_hits=d["resident"],
                  duplicates=d["dup"], cache_growth=d["cached"], reached_capacity=b["cached"] == b["cap"],
                  ram_hit_pct=100*d["resident"]/d["rows"], duplicate_pct=100*d["dup"]/d["rows"],
                  read_pct=100*d["reads"]/d["rows"], wait_s=d["wait_us"]/1e6, io_s=d["io_us"]/1e6,
                  read_coverage_pct=100*d["reads"]/(upper-lower) if upper > lower else None)
    return result


def novel(root, tag, n, records, workers=None, is_repeat=None):
    if workers is None or is_repeat is None:
        _, profile, repeat = resolve_profile(load_profiles(root), tag)
        if workers is None:
            workers = profile_workers(profile)
        if is_repeat is None:
            is_repeat = repeat
    stem = f"{tag}novel-{n}"
    a = one(root / (stem + ".jsonl"))
    c = one(root / (stem + "-egcounts.jsonl"))
    result = validate(a, c, n, workers)
    if is_repeat:
        totals = read(root / (stem + "-requests.json"))
        check(type(totals) is dict and set(totals) == {"requests", "prompt_tokens"}
              and all(integer(v) for v in totals.values())
              and totals["requests"] == 1 and totals["prompt_tokens"] == n,
              "other traffic during repeat")
        result["traffic"] = totals
    result["thermal"] = thermal(read(root / (stem + "-thermal.json")), n, result["io"]["seconds"])
    clock = [c["before_ms"], c["after_ms"]] if "before_ms" in c else None
    result["worker_bounds"] = dict(before=c["before"], after=c["after"], monotonic_ms=clock)
    result["engine"] = interior(records, c["before"][2], c["after"][2], clock)
    return result


def ordinary_windows(root, tag, midnight, workers=None):
    if not midnight or not (root / (tag+"-egio.jsonl")).exists():
        return {}
    observation = monitor(root, tag, midnight) if workers is None else monitor(root, tag, midnight, workers)
    samples = {s[0]: s[2] for s in read(root / (tag+"-egio.jsonl"))}
    records = counters(root / (tag+"-counters.log"))
    windows = {}
    for w in observation["windows"]:
        if w["window"] not in {f"{tag}-{n}" for n in SIZES}:
            continue
        n = int(w["window"].split("-")[-1])
        check(w["rc"] == 0 and n not in windows, "ambiguous ordinary window")
        if "io" in w:
            w["engine"] = interior(records, samples[w["first"]], samples[w["last"]])
        windows[n] = w
    return windows


def change(ref, trial):
    return dict(ttft_delta_s=trial["ttft_s"]-ref["ttft_s"],
                ttft_change_pct=100*(trial["ttft_s"]/ref["ttft_s"]-1),
                prefill_change_pct=100*(trial["prefill_tps"]/ref["prefill_tps"]-1),
                pause_delta_s=trial["thermal"]["pause_s"]-ref["thermal"]["pause_s"])


def report(root, tags, sizes=SIZES, midnight=None, controls_only=False):
    check(tags and tags[0] == "p17j" and len(set(tags)) == len(tags)
          and all(re.fullmatch("p17[a-z]+", t) for t in tags), "start with p17j and use distinct tags")
    profiles = load_profiles(root)
    resolved = {}
    for tag in tags:
        with context(tag + " profile"):
            base_tag, profile, is_repeat = resolve_profile(profiles, tag)
            workers = profile_workers(profile)
        resolved[tag] = (base_tag, workers, is_repeat)
    result, reference, prefixes, first = [], {}, {}, {}
    for tag in tags:
        base_tag, workers, is_repeat = resolved[tag]
        with context(tag + " logs"):
            logs = [] if controls_only else counters(root / (tag+"-novel-counters.log"))
            windows = ordinary_windows(root, tag, midnight, workers)
        for n in sizes:
            group = dict(tag=tag, tokens=n)
            if tag == "p17j" or any((root / f"{tag}-{n}{suffix}").exists()
                                     for suffix in (".jsonl", "-thermal.json")):
                with context(f"{tag}-{n}"):
                    normal = group["ordinary"] = notebook(root, tag, n)
                if n in windows:
                    win = windows[n]
                    check(abs(win["end"]-win["start"]-normal["thermal"]["harness_s"]) < 2,
                          "ordinary event duration")
                    normal["monitor"] = win
            if tag == "p17j":
                reference[n] = group
            if not controls_only:
                if is_repeat:
                    check((base_tag, n) in first, "repeat needs its original run")
                with context(f"{tag}novel-{n}"):
                    trial = group["novel"] = novel(root, tag, n, logs, workers, is_repeat)
                base = reference[n]["novel"]
                prefix = trial["prefix_set"]
                if tag == "p17j":
                    check(prefix == 0, "J prefix")
                check(prefixes.setdefault(tag, prefix) == prefix and
                      len(set(prefixes.values())) == len(prefixes), "inconsistent or reused prefix")
                check(base["body_hash"] == trial["body_hash"] and
                      (tag == "p17j" or trial["input_hash"] != base["input_hash"]), "unmatched novel body")
                if "traffic" in trial:
                    previous = first.get((base_tag, n))
                    check(previous is not None, "repeat needs its original run")
                    before = previous["worker_bounds"]
                    after = trial["worker_bounds"]
                    check(previous["prefix_set"] + prefix == 9
                          and before["after"][0] < after["before"][0]
                          and before["monotonic_ms"] and after["monotonic_ms"]
                          and before["monotonic_ms"][1] < after["monotonic_ms"][0]
                          and before["after"][1] == after["before"][1]
                          and all(x <= y for x, y in zip(before["after"][2:], after["before"][2:])),
                          "prefix, worker lifetime or repeat order")
                    group["vs_first"] = change(previous, trial)
                else:
                    first[tag, n] = trial
                group["vs_ordinary_j"] = change(reference[n]["ordinary"], trial)
                if "ordinary" in group:
                    group["vs_own_ordinary"] = change(group["ordinary"], trial)
                if tag != "p17j":
                    group["vs_novel_j"] = change(base, trial)
            result.append(group)
    return result


def display(groups):
    print("Ordinary notebook and novel retrieval. All prompts have zero KV reuse.")
    print("tag   tokens   workload  exact  TTFT_s prefill_t/s  vsOrdJ%  vsOwn%  vsNewJ%  pause_s  device_MiB")
    def pct(group, key):
        return f"{group[key]['prefill_change_pct']:+7.2f}" if key in group else "      -"
    for g in groups:
        for key in ("ordinary", "novel"):
            if key not in g:
                continue
            r = g[key]
            t = r["thermal"]
            score = str(r.get("correct", "-"))
            diffs = g if key == "novel" else {}
            print(f"{g['tag']:5} {g['tokens']:6}   {key:8} {score:5} {r['ttft_s']:7.2f} {r['prefill_tps']:11.2f}"
                  f"  {pct(diffs,'vs_ordinary_j')} {pct(diffs,'vs_own_ordinary')} {pct(diffs,'vs_novel_j')}"
                  f"  {t['pause_s']:7.2f} {t['device_read_mib']:11.2f}")
    if not any("novel" in g or "io" in g.get("ordinary", {}).get("monitor", {}) for g in groups):
        return
    print("Worker and process reads. Ordinary windows use only interior monitor samples.")
    print("Engine percentages cover interior samples. RAM excludes duplicate requests in each batch.")
    print("tag   tokens   workload   seconds      reads  worker_MiB proc_MiB    amp  engine_rows   reads    RAM    dup   read_cov")
    for g in groups:
        for key in ("ordinary", "novel"):
            r = g.get(key, {})
            sample = r.get("monitor", r)
            if "io" not in sample:
                continue
            io, eng = sample["io"], sample.get("engine")
            amp = io["worker_read_amplification"]
            amp_text = f"{amp:6.2f}" if amp is not None else "     -"
            detail = "unavailable"
            if eng and "rows" in eng:
                cov = eng["read_coverage_pct"]
                coverage = f"{cov:7.2f}%" if cov is not None else "       -"
                detail = (f"{eng['rows']:11} {eng['read_pct']:6.2f}% {eng['ram_hit_pct']:6.2f}%"
                          f" {eng['duplicate_pct']:6.2f}% {coverage}")
            print(f"{g['tag']:5} {g['tokens']:6}   {key:8} {io['seconds']:8.2f} {io['worker_reads']:10}"
                  f" {io['worker_read_bytes']/MIB:11.2f} {io['process_read_bytes']/MIB:8.2f} {amp_text}  {detail}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*", default=["p17j"])
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--size", type=int, choices=SIZES)
    parser.add_argument("--event-midnight", help="date and offset for ordinary monitor alignment")
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    groups = report(args.root, args.tags, [args.size] if args.size else SIZES,
                    args.event_midnight, args.controls_only)
    if args.json:
        print(json.dumps(groups, indent=2, allow_nan=False))
    else:
        display(groups)


if __name__ == "__main__":
    try:
        main()
    except AuditError as exc:
        sys.exit("Novel retrieval audit failed — " + str(exc))
