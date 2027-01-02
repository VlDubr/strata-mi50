#!/usr/bin/env python3
"""Validate all 108 warm EgReader small-batch measurements and compare thread pools.

Reads p17-egsmall17u.jsonl from --root (default: script directory). Use --table
for a compact report across layers, batch sizes, pauses, and thread pools.
"""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_NAME = "p17-egsmall17u.jsonl"
POOLS = (16, 32, 64)
LAYERS = (1, 2)
ROWS_BY_LAYER = {
    1: (0, 1, 2, 4, 8, 16, 24, 32, 48, 96, 256),
    2: (0, 1, 2, 4, 8, 16, 24),
}
PAUSES = (0, 300)
ROUNDS = 6
EVENTS = 384
NOTIFIES = ("none", "one", "all")

INT_FIELDS = ("threads", "layers", "rows_each", "pause_us", "jobs_each", "rounds", "events")
FLOAT_FIELDS = (
    "p50_us", "p95_us", "p99_us", "max_us",
    "submit_p50_us", "submit_p95_us", "first_p95_us", "tail_p95_us",
    "sum_ms", "wall_ms", "user_ms", "system_ms", "cpu_ms",
    "cpu_us_event", "caller_us_event",
    "worker_nvcsw_event", "worker_nivcsw_event",
)
FIELDS = frozenset(INT_FIELDS + FLOAT_FIELDS + ("notify",))
COMPARE = ("p50_us", "p95_us", "p99_us", "submit_p50_us", "cpu_us_event")
BANDS = (
    (1, "control_0", (0,)),
    (1, "small_1_8", (1, 2, 4, 8)),
    (1, "mid_16_48", (16, 24, 32, 48)),
    (1, "large_96_256", (96, 256)),
    (2, "control_0", (0,)),
    (2, "small_1_8", (1, 2, 4, 8)),
    (2, "mid_16_24", (16, 24)),
)


def schedule():
    for threads in POOLS:
        for layers in LAYERS:
            for rows_each in ROWS_BY_LAYER[layers]:
                for pause_us in PAUSES:
                    yield threads, layers, rows_each, pause_us


PLAN = tuple(schedule())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(items):
    result = dict(items)
    check(len(result) == len(items), "duplicate JSON key")
    return result


def reject_constant(_):
    raise ValueError("non-finite JSON number")


def read(path):
    text = path.read_text(encoding="utf-8-sig")
    check(bool(text) and text.endswith("\n"), "missing final newline")
    rows = []
    for i, line in enumerate(text.splitlines(), 1):
        try:
            obj = json.loads(line, object_pairs_hook=unique, parse_constant=reject_constant)
        except (ValueError, RecursionError):
            raise ValueError(f"line {i}: invalid JSON, non-finite number, or duplicate key") from None
        check(type(obj) is dict, f"line {i}: expected JSON object")
        rows.append(obj)
    return rows


def uint(x):
    return type(x) is int and 0 <= x < 2**64


def nonneg(x):
    return type(x) in (int, float) and math.isfinite(x) and 0 <= x < 2**64


def expected_jobs(threads, rows_each):
    if rows_each == 0:
        return 0
    chunk = max(1, rows_each // (4 * threads))
    return (rows_each + chunk - 1) // chunk


def expected_notify(threads, jobs_each):
    if jobs_each == 0:
        return "none"
    return "one" if jobs_each < threads else "all"


def valid(r, expected):
    threads, layers, rows_each, pause_us = expected
    check(type(r) is dict and r.keys() == FIELDS, "schema")
    check(all(uint(r[k]) for k in INT_FIELDS), "integer field")
    check(all(nonneg(r[k]) for k in FLOAT_FIELDS), "nonnegative finite measurement")
    check((r["threads"], r["layers"], r["rows_each"], r["pause_us"]) == expected, "matrix order")
    check(r["rounds"] == ROUNDS and r["events"] == EVENTS, "rounds or events")
    jobs = expected_jobs(threads, rows_each)
    notify = expected_notify(threads, jobs)
    check(r["jobs_each"] == jobs and type(r["notify"]) is str and r["notify"] == notify,
          "jobs or notify path")

    p50, p95, p99, mx = r["p50_us"], r["p95_us"], r["p99_us"], r["max_us"]
    sub50, sub95 = r["submit_p50_us"], r["submit_p95_us"]
    first95, tail95 = r["first_p95_us"], r["tail_p95_us"]
    check(0 < p50 <= p95 <= p99 <= mx, "quantile order")
    check(0 < sub50 <= sub95 and sub50 <= p50 and sub95 <= first95 <= p95, "submit/first quantile order")
    if layers == 1:
        check(first95 == p95, "single-layer first_p95 mismatch")
    check(tail95 <= p95, "tail quantile exceeds p95")

    sum_ms, wall_ms = r["sum_ms"], r["wall_ms"]
    check(sum_ms > 0 and wall_ms >= sum_ms, "wall/sum latency")
    if pause_us > 0:
        check(wall_ms >= sum_ms + EVENTS * pause_us / 1000.0 - 0.001, "paused wall time below sleep floor")
    check(sum_ms <= EVENTS * (mx + 0.0005) / 1000.0 + 0.000051, "sum_ms exceeds max bound")
    check(sum_ms + 0.000051 >= (EVENTS // 2) * max(0.0, p50 - 0.0005) / 1000.0, "sum_ms below p50 bound")

    cpu_ms = r["cpu_ms"]
    check(abs(r["user_ms"] + r["system_ms"] - cpu_ms) <= 0.001501, "CPU accounting")
    check(abs(r["cpu_us_event"] - cpu_ms * 1000.0 / EVENTS) <= 0.0005 + 0.5 / EVENTS + 1e-6,
          "CPU per event accounting")
    check(r["caller_us_event"] <= r["cpu_us_event"], "caller CPU exceeds process CPU")
    check(cpu_ms <= (threads + 1) * wall_ms + 0.001, "CPU exceeds pool capacity")
    for field in ("worker_nvcsw_event", "worker_nivcsw_event"):
        scaled = r[field] * EVENTS
        check(abs(scaled - round(scaled)) <= 0.0000501 * EVENTS, "context switch rounding")


def compare(row, ref):
    out = {}
    for k in COMPARE:
        a, b = row[k], ref[k]
        out[k] = dict(delta=round(a - b, 3), ratio=round(a / b, 4) if b else None)
    return out


def band_summary(entries, ref_key):
    result = []
    for layers, name, sizes in BANDS:
        subset = [e for e in entries if e["threads"] == 64 and e["layers"] == layers and e["rows_each"] in sizes]
        stats = {}
        for k in ("p50_us", "p95_us", "p99_us", "cpu_us_event"):
            vals = [(e[ref_key][k]["delta"], e["rows_each"], e["pause_us"]) for e in subset]
            lo = min(vals, key=lambda item: item[0])
            hi = max(vals, key=lambda item: item[0])
            stats[k] = dict(
                min_delta=lo[0],
                max_delta=hi[0],
                worst_case=dict(rows_each=hi[1], pause_us=hi[2]),
            )
        result.append(dict(layers=layers, band=name, rows_each=list(sizes), cases=len(subset), deltas=stats))
    return result


def report(rows):
    check(len(rows) == len(PLAN), f"expected exactly {len(PLAN)} measurements")
    index = {}
    for i, (r, entry) in enumerate(zip(rows, PLAN), 1):
        try:
            valid(r, entry)
        except ValueError as exc:
            raise ValueError(f"line {i}: {exc}") from None
        check(entry not in index, "duplicate matrix case")
        index[entry] = r

    entries = []
    for layers in LAYERS:
        for pause_us in PAUSES:
            for rows_each in ROWS_BY_LAYER[layers]:
                ref16 = index[16, layers, rows_each, pause_us]
                ref32 = index[32, layers, rows_each, pause_us]
                for threads in POOLS:
                    r = index[threads, layers, rows_each, pause_us]
                    item = dict(r)
                    item["worker_us_event"] = round(r["cpu_us_event"] - r["caller_us_event"], 3)
                    item["vs16"] = compare(r, ref16)
                    item["vs32"] = compare(r, ref32)
                    entries.append(item)

    return dict(
        cases=len(entries),
        rounds=ROUNDS,
        events=EVENTS,
        pools=list(POOLS),
        summary_64_vs16=band_summary(entries, "vs16"),
        summary_64_vs32=band_summary(entries, "vs32"),
        rows=entries,
    )


def table(result):
    lines = [
        f"Warm EgReader small-batch latency and CPU ({result['cases']} cases, {result['events']} events = {result['rounds']} rounds).",
        "Deltas (d50/d95/d99/dCPU) are vs 16 threads at the same layers, rows_each, and pause_us.",
    ]
    current = None
    for e in result["rows"]:
        block = (e["layers"], e["pause_us"])
        if block != current:
            current = block
            lines.append(f"\nlayers={e['layers']}, pause_us={e['pause_us']}")
            lines.append(
                "rows  T jobs  not |  p50_us  p95_us  p99_us  sub50 tail95 |  cpu_us cal_us  nvcsw nivcsw |  d50_16  d95_16  d99_16  dCPU_16"
            )
        v = e["vs16"]
        lines.append(
            f"{e['rows_each']:4d} {e['threads']:2d} {e['jobs_each']:4d} {e['notify']:>4s} |"
            f" {e['p50_us']:7.1f} {e['p95_us']:7.1f} {e['p99_us']:7.1f} {e['submit_p50_us']:6.1f} {e['tail_p95_us']:6.1f} |"
            f" {e['cpu_us_event']:7.1f} {e['caller_us_event']:6.1f} {e['worker_nvcsw_event']:6.1f} {e['worker_nivcsw_event']:6.2f} |"
            f" {v['p50_us']['delta']:+7.1f} {v['p95_us']['delta']:+7.1f} {v['p99_us']['delta']:+7.1f} {v['cpu_us_event']['delta']:+8.1f}"
        )

    lines.append("\n64-thread risk summary (delta range in us vs 16 threads):")
    lines.append(" L band            |     d50_us (min..max) |     d95_us (min..max) |     d99_us (min..max) |     dCPU_us (min..max)")
    for b in result["summary_64_vs16"]:
        d = b["deltas"]
        def span(k):
            return f"{d[k]['min_delta']:+7.1f} .. {d[k]['max_delta']:+7.1f}"
        lines.append(
            f" {b['layers']} {b['band']:<15s} | {span('p50_us'):>21s} | {span('p95_us'):>21s} |"
            f" {span('p99_us'):>21s} | {span('cpu_us_event'):>22s}"
        )
    return "\n".join(lines)


def resolve_path(root, file_arg):
    if file_arg is None:
        return (root if root is not None else HERE) / DEFAULT_NAME
    if root is None or file_arg.is_absolute():
        return file_arg
    return root / file_arg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None,
                        help=f"directory containing {DEFAULT_NAME} (default: script directory)")
    parser.add_argument("--table", action="store_true", help="print aligned comparison tables")
    parser.add_argument("file", nargs="?", type=Path, default=None,
                        help=f"optional JSONL path (default: {DEFAULT_NAME} under --root)")
    args = parser.parse_args(argv)
    path = resolve_path(args.root, args.file)
    try:
        result = report(read(path))
    except (OSError, UnicodeError):
        parser.error("unreadable input")
    except ValueError as exc:
        parser.error(str(exc))
    if args.table:
        print(table(result))
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
