#!/usr/bin/env python3
"""Check all 80 EgReader measurements. Use --table for the paired medians."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

DEFAULT = Path(__file__).with_name("p17-egscale17t.jsonl")
MIB = 1024**2
POOLS = (8, 16, 32, 48, 64)
BLOCKS = ((8,16,64,32), (16,32,8,64), (32,64,16,8), (64,8,32,16),
          (16,32,64,48), (32,48,16,64), (48,64,32,16), (64,16,48,32))
# Aggregate page crossings from make_plan, full table, checks=256, passes 1..4.
CROSS = {
    1820: (138,152,145,143), 1821: (139,127,144,125),
    1822: (140,137,122,153), 1823: (121,116,121,123),
    1824: (133,129,125,114), 1825: (137,128,121,122),
    1826: (128,122,130,125), 1827: (115,138,125,130),
    1840: (1031,1047,1005,983), 1841: (1013,1021,1036,959),
    1842: (1012,1048,999,1006), 1843: (1024,976,1013,1027),
    1844: (1011,1000,1023,1057), 1845: (1015,1095,980,998),
    1846: (985,1026,1010,1000), 1847: (1108,1003,1028,983),
}
COUNTERS = ("seed pass threads active rows verified cross_512 cross_4096 read_bytes "
            "write_bytes logical_bytes rchar syscr raw_rchar raw_syscr").split()
VALUES = "wall_ms user_ms system_ms cpu_ms rows_s bytes_row amplification".split()
FIELDS = set(COUNTERS + VALUES + "mode reader sample noatime revisit initial peak final".split())
PAIRED = ("wall_ms", "read_bytes", "cpu_ms")


def schedule():
    for i, block in enumerate(BLOCKS):
        for n in ((4096,32768) if i % 2 == 0 else (32768,4096)):
            seed = (1820 if n == 4096 else 1840) + i
            for number, threads in enumerate(block, 1):
                yield n, seed, number, threads, False
                if i in (0,4):
                    yield n, seed, number, threads, True


PLAN = tuple(schedule())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(items):
    result = dict(items)
    check(len(result) == len(items), "duplicate JSON key")
    return result


def read(path):
    text = path.read_text(encoding="utf-8-sig")
    check(text.endswith("\n"), "missing final newline")
    rows = []
    for i, line in enumerate(text.splitlines(),1):
        try:
            rows.append(json.loads(line, object_pairs_hook=unique))
        except (ValueError, RecursionError):
            raise ValueError(f"line {i}: invalid JSON or duplicate key") from None
    return rows


def uint(x):
    return type(x) is int and 0 <= x < 2**64


def valid(r, expected):
    n, seed, number, threads, again = expected
    check(type(r) is dict and r.keys() == FIELDS, "schema")
    check(all(uint(r[k]) for k in COUNTERS), "integer counter")
    check(all(type(r[k]) in (int,float) and 0 <= r[k] < 2**64
              and math.isfinite(r[k]) for k in VALUES), "nonnegative finite measurement")
    check((r["rows"],r["seed"],r["pass"],r["threads"]) == (n,seed,number,threads)
          and r["revisit"] is again, "controller order")
    check(r["mode"] == "buffered" and r["reader"] == "EgReader" and r["sample"] is False
          and r["noatime"] is True and r["verified"] == 256 and 0 < r["active"] <= threads,
          "probe or verification")
    check(r["cross_512"] == n//4 and r["cross_4096"] == CROSS[seed][number-1], "page plan")
    check(r["syscr"] == n and r["raw_syscr"] == n+1 and r["rchar"] == r["logical_bytes"] == 144*n
          and 0 < r["raw_rchar"]-r["rchar"] < 1024 and r["write_bytes"] == 0, "I/O accounting")
    wall, rate, disk = r["wall_ms"], r["rows_s"], r["read_bytes"]
    # C++ prints wall and CPU with four decimal places, rows/s with two.
    check(wall > .00005 and rate > 0 and
          n*1000/(wall+.00005)-.005001 <= rate <= n*1000/(wall-.00005)+.005001,
          "rounded throughput")
    check(abs(r["user_ms"]+r["system_ms"]-r["cpu_ms"]) <= .000150001, "CPU accounting")
    check(abs(r["bytes_row"]-disk/n) <= .000500001 and
          abs(r["amplification"]-disk/(144*n)) <= .000005001, "byte accounting")
    for field in ("initial","peak","final"):
        snap = r[field]
        check(type(snap) is list and len(snap) == 3 and all(uint(x) for x in snap)
              and 0 < snap[0] < 200000 and 0 < snap[1] < 200000 and snap[2] == 0, "sensor snapshot")
    # Final was sampled separately, outside the poll loop.
    for i, limit in enumerate((66000,92000)):
        check(r["initial"][i] <= r["peak"][i] < limit, "monitored peak")


def paired(pairs, field):
    values = [(a[field], b[field]) for a,b in pairs]
    ratios = [a/b for a,b in values if b]
    return dict(median_delta=median(a-b for a,b in values),
                median_ratio=median(ratios) if ratios else None,
                defined=len(ratios), lower=sum(a<b for a,b in values))


def report(rows):
    check(len(rows) == len(PLAN), "expected exactly 80 measurements")
    index = {}
    for i,(r,entry) in enumerate(zip(rows,PLAN),1):
        try:
            valid(r,entry)
        except ValueError as exc:
            raise ValueError(f"line {i}: {exc}") from None
        n, seed, _, threads, again = entry
        key = (n,again,threads,seed)
        check(key not in index, "duplicate seed in pool")
        index[key] = r
    result = []
    for n in (4096,32768):
        for again in (False,True):
            for threads in POOLS:
                seeds = sorted(k[3] for k in index if k[:3] == (n,again,threads))
                group = [index[n,again,threads,s] for s in seeds]
                refs = [index[n,again,16,s] for s in seeds]
                pairs = list(zip(group,refs))
                fields = ("wall_ms","rows_s","cpu_ms","user_ms","system_ms","read_bytes","active")
                med = {k:median(r[k] for r in group) for k in fields}
                med["amplification"] = med["read_bytes"]/(144*n)
                med["reference_fraction"] = median(r["read_bytes"]/((n+r["cross_4096"])*4096)
                                                   for r in group)
                item = dict(rows=n, revisit=again, threads=threads, seeds=seeds, pairs=len(seeds),
                            median=med, min_active=min(r["active"] for r in group),
                            peak_mc=[max(r["peak"][j] for r in group) for j in (0,1)],
                            vs16={k:paired(pairs,k) for k in PAIRED})
                if again:
                    repeat = [(index[n,True,threads,s],index[n,False,threads,s]) for s in seeds]
                    item["vs_first_same_pass"] = {k:paired(repeat,k) for k in PAIRED}
                result.append(item)
    return result


def table(groups):
    print("Medians across seeds. Deltas are paired with 16 threads for the same seed and visit.")
    print("Ratio columns show median paired percent change and the number of defined ratios.")
    for g in groups:
        if g["threads"] == POOLS[0]:
            print(f"\n{g['rows']} rows, " + ("immediate revisit" if g["revisit"] else "first visit"))
            print("  T  N active wall_ms read_MiB  cpu_ms   rows/s | dWall_ms dRead_MiB dCPU_ms | Wall%/n  Read%/n   CPU%/n")
        m = g["median"]
        v = g["vs16"]
        def pct(k):
            value = v[k]["median_ratio"]
            return f"{100*(value-1):+6.1f}/{v[k]['defined']}" if value is not None else "     -/0"
        print(f"{g['threads']:3} {g['pairs']:2} {m['active']:6.1f} {m['wall_ms']:7.2f}"
              f" {m['read_bytes']/MIB:8.3f} {m['cpu_ms']:7.2f} {m['rows_s']:8.0f} |"
              f" {v['wall_ms']['median_delta']:+8.2f} {v['read_bytes']['median_delta']/MIB:+9.3f}"
              f" {v['cpu_ms']['median_delta']:+7.2f} | " + " ".join(pct(k) for k in PAIRED))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("file", nargs="?", type=Path, default=DEFAULT)
    args = parser.parse_args()
    try:
        groups = report(read(args.file))
    except (OSError, UnicodeError):
        parser.error("unreadable input")
    except ValueError as exc:
        parser.error(str(exc))
    if args.table:
        table(groups)
    else:
        print(json.dumps(groups, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
