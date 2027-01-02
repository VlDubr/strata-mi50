#!/usr/bin/env python3
"""Check the perf17 Engram probe JSONL and report paired direct/buffered ratios."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SIZES = (4096, 16384, 50000)
ORDER = SIZES + SIZES[::-1] + SIZES
PLAN = [(1701+i, size, revisit) for i, size in enumerate(ORDER)
        for revisit in ([False, True] if i < 3 else [False])]
METRICS = ("wall_ms", "read_bytes", "rchar", "syscr", "cpu_ms", "user_ms", "system_ms")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def unique(items):
    result = {}
    for key, value in items:
        check(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def read(path):
    with path.open(encoding="utf-8-sig") as src:
        return [json.loads(line, object_pairs_hook=unique) for line in src]


def integer(x):
    check(type(x) is int and 0 <= x < 2**64, "invalid counter")
    return x


def number(x):
    check(type(x) in (float, int) and math.isfinite(x) and x >= 0, "invalid measurement")
    return x


def ratio(num, den):
    return num/den if den else None


def temperatures(record):
    values = {}
    for key in ("initial", "peak", "final"):
        snap = record[key]
        check(isinstance(snap, list) and len(snap) == 3, "temperature snapshot")
        a, b, alarm = snap
        check(integer(alarm) == 0, "alarm")
        check(0 < integer(a) < 200000 and 0 < integer(b) < 200000, "temperature range")
        values[key] = [a/1000, b/1000]
    # The final snapshot is taken separately after the polling loop.
    for j, limit in enumerate((66, 92)):
        check(values["initial"][j] <= values["peak"][j] < limit, "invalid monitored peak")
    return values


def validate_pass(row, index, n):
    mode = "buffered" if index in (1, 4) else "direct"
    check(integer(row["pass"]) == index and row["mode"] == mode, "ABBA order")
    check(integer(row["threads"]) == 16 and integer(row["rows"]) == n, "workload")
    wide, page = integer(row["cross_512"]), integer(row["cross_4096"])
    full, rem = divmod(n, 32)
    check(8*full + max(0, rem-24) <= wide <= 8*full + min(8, rem)
          and page <= wide, "row crossing counts")
    got = integer(row["rchar"])
    expected = 144*n if mode == "buffered" else 512*(n+wide)
    check(got == expected, "read length")
    calls = integer(row["syscr"])
    check(calls >= n and integer(row["raw_syscr"]) == calls+1, "read calls")
    check(0 < integer(row["raw_rchar"])-got < 1024, "proc sample size")
    wall, rate = number(row["wall_ms"]), number(row["rows_s"])
    check(wall > 0.0005 and rate > 0 and
          n*1000/(wall+0.0005)-0.005001 <= rate <= n*1000/(wall-0.0005)+0.005001,
          "rounded throughput")
    cpu = number(row["cpu_ms"])
    check(abs(number(row["user_ms"])+number(row["system_ms"])-cpu) <= 0.001501, "CPU accounting")
    disk = integer(row["read_bytes"])
    check(abs(number(row["bytes_row"])-disk/n) <= 0.000501 and
          abs(number(row["amplification"])-disk/(144*n)) <= 0.0000501, "byte accounting")
    return wide, page


def totals(runs):
    data = {field: sum(r[field] for r in runs) for field in METRICS}
    n = sum(r["rows"] for r in runs)
    buffered = runs[0]["mode"] == "buffered"
    reference = (n+sum(r["cross_4096"] for r in runs))*4096 if buffered else data["rchar"]
    disk = data["read_bytes"]
    data.update(rows=n, bytes_row=disk/n, amplification=disk/(144*n), rows_s=n*1000/data["wall_ms"],
                reference_bytes=reference, accounted_fraction=disk/reference,
                below_reference_passes=sum(r["read_bytes"] < (
                    (r["rows"]+r["cross_4096"])*4096 if buffered else r["rchar"]) for r in runs))
    return data


def analyze(record, expected, layouts):
    seed, n, revisit = expected
    check(integer(record["seed"]) == seed and record["revisit"] is revisit, "seed or revisit order")
    check(integer(record["verified"]) == 256 and record["sample"] is False, "verification")
    check(integer(record["mem_align"]) == integer(record["off_align"]) == 512, "alignment")
    temperatures_c = temperatures(record)
    runs = record["runs"]
    check(isinstance(runs, list) and len(runs) == 4, "pass count")
    layout = [validate_pass(r, i, n) for i, r in enumerate(runs, 1)]
    check(layouts.setdefault(seed, layout) == layout, "changed revisit sample")
    a = totals([runs[0], runs[3]])
    b = totals(runs[1:3])
    return dict(seed=seed, count=n, revisit=revisit, temperatures_C=temperatures_c,
                buffered=a, direct=b, direct_over_buffered={k: ratio(b[k], a[k]) for k in METRICS})


def summary(group):
    ratios = {}
    for key in METRICS:
        values = [r["direct_over_buffered"][key] for r in group]
        defined = [x for x in values if x is not None]
        ratios[key] = dict(defined=len(defined), median=median(defined) if defined else None)
    medians = {}
    for mode in ("buffered", "direct"):
        medians[mode] = {key: median(r[mode][key] for r in group)
                         for key in METRICS + ("bytes_row", "accounted_fraction", "rows_s")}
    peaks = [r["temperatures_C"]["peak"] for r in group]
    return dict(count=group[0]["count"], revisit=group[0]["revisit"], cycles=len(group),
                seeds=[r["seed"] for r in group], direct_over_buffered=ratios,
                median_totals=medians, median_peak_C=[median(col) for col in zip(*peaks)],
                max_peak_C=[max(col) for col in zip(*peaks)])


def report(records):
    check(len(records) == len(PLAN), "expected twelve cycles")
    layouts = {}
    cycles = []
    for index, (record, expected) in enumerate(zip(records, PLAN), 1):
        try:
            cycles.append(analyze(record, expected, layouts))
        except (ValueError, KeyError, TypeError, OverflowError) as err:
            raise ValueError(f"record {index} failed ({err})") from err
    groups = [summary([row for row in cycles if row["count"] == n and row["revisit"] == revisit])
              for n in SIZES for revisit in (False, True)]
    repeats = []
    for first, again in zip(cycles, cycles[1:]):
        if again["revisit"]:
            ratios = {mode: {k: ratio(again[mode][k], first[mode][k]) for k in METRICS}
                      for mode in ("buffered", "direct")}
            repeats.append(dict(count=first["count"], seed=first["seed"], revisit_over_first=ratios))
    return dict(temperature_order=["NVMe Composite", "NVMe Sensor 1"], groups=groups,
                same_seed_repeats=repeats, cycles=cycles)


def table(result):
    fields = ("wall_ms", "read_bytes", "rchar", "syscr", "cpu_ms")
    lines = ["Median direct / buffered ratios. Temperatures are cycle peaks in C.",
             "  count  visit  n      wall read_bytes    rchar    syscr      CPU  defined_IO  Composite  Sensor1"]
    for group in result["groups"]:
        ratios = group["direct_over_buffered"]
        values = [ratios[k]["median"] for k in fields]
        cols = " ".join(f"{v:8.4f}" if v is not None else "      NA" for v in values)
        visit = "again" if group["revisit"] else "first"
        a, b = group["median_peak_C"]
        lines.append(f"{group['count']:7d}  {visit}  {group['cycles']}  {cols}  "
                     f"{ratios['read_bytes']['defined']:10d}  {a:9.3f} {b:8.3f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, default=HERE / "p17-egprobe17s.jsonl")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--table", action="store_true", help="print the six grouped medians")
    mode.add_argument("--summary", action="store_true", help="omit per-seed totals")
    args = parser.parse_args()
    try:
        result = report(read(args.log))
        if args.summary:
            del result["cycles"]
        print(table(result) if args.table else json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
