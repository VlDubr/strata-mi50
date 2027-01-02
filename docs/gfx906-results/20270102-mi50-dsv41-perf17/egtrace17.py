#!/usr/bin/env python3
"""Validate and summarize offline Engram replay traces for perf17.

Reads p17trace17-meta.jsonl and p17trace17.jsonl from --root (default: script
directory). Use --compare PATH to verify an alternate warm_slots17 replay with
the same metadata; only post-snapshot frames (10 and 17) may differ.
"""
import argparse, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
META_NAME, TRACE_NAME = "p17trace17-meta.jsonl", "p17trace17.jsonl"
CAPS = (512, 2048, 4096)
MIB, ROW_BYTES, RECORD_BYTES, SNAP_META, SNAP_LIMIT = 1024**2, 144, 152, 152, 512 * 1024**2
WARM_MAX = (SNAP_LIMIT - SNAP_META) // RECORD_BYTES
LOOKUPS_PER_TOKEN, MAX_TOKENS = 48, 262144
HEX64 = re.compile(r"[a-f0-9]{64}")
ROW_KEYS = frozenset(("mib", "index", "tokens", "initial", "hits", "duplicates", "misses", "final", "evictions"))
LOG_KEYS = frozenset(("index", "source", "size", "seed", "prefix", "body_hash", "token_hash"))
STRESS_KEYS = frozenset(("index", "source", "size", "seed", "token_hash"))
RESET_KEYS = frozenset(("index", "reset"))
NOTES = [
    "Offline model: mi50_engram_trace17.cpp stores a 1-byte placeholder per 144-byte IQ4_NL row and reads no table data.",
    "Counts assume serial 3,072-token batches where each layer inserts into cache before the next layer starts.",
    "Modelled misses, evictions and payload MiB are not real SSD I/O, bandwidth, latency, or NAND wear.",
    "hits, duplicates and misses are disjoint and sum to tokens * 48 (2 tables * 3 n-gram orders * 8 heads).",
    "Snapshot cap is 512 MiB (120B header, 8B key/record, 32B digest): max 3,532,044 rows (485.05 MiB payload).",
]


class AuditError(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise AuditError(reason)


def is_uint(v): return type(v) is int and v >= 0
def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate JSON key")
    return obj
def check_hex(val, label): check(type(val) is str and HEX64.fullmatch(val) is not None, f"invalid {label}")


def read_jsonl(path):
    def bad(_): raise AuditError("non-finite JSON number")
    text = path.read_text(encoding="utf-8-sig")
    check(text.endswith("\n"), f"{path.name}: missing final newline")
    rows = [json.loads(s, object_pairs_hook=unique, parse_constant=bad) for s in text.splitlines()]
    check(bool(rows) and all(type(r) is dict for r in rows), f"{path.name}: expected JSON object lines")
    return rows


def validate_meta(meta):
    check(len(meta) == 18 and [m.get("index") for m in meta] == list(range(18)), "meta length or index sequence")
    resets = {9: "snapshot", 11: "empty", 16: "snapshot"}
    for i, m in enumerate(meta):
        if i in resets:
            check(set(m) == RESET_KEYS and m["reset"] == resets[i], f"meta[{i}] reset schema")
        elif i < 11:
            check(set(m) == LOG_KEYS and m["source"] == "field_logs" and all(is_uint(m[k]) for k in ("size", "seed", "prefix"))
                  and m["size"] == (131072 if i == 0 else 262040), f"meta[{i}] field_logs schema")
            check_hex(m["body_hash"], f"meta[{i}].body_hash")
            check_hex(m["token_hash"], f"meta[{i}].token_hash")
        else:
            check(set(m) == STRESS_KEYS and m["source"] == "uniform_ids" and m["size"] == 262040
                  and is_uint(m["seed"]), f"meta[{i}] uniform_ids schema")
            check_hex(m["token_hash"], f"meta[{i}].token_hash")
    check(meta[0]["seed"] == 41 and meta[0]["prefix"] == 0, "meta[0] seed/prefix")
    for i in (1, 8, 10):
        check(all(meta[i][k] == meta[1][k] for k in ("seed", "prefix", "body_hash", "token_hash"))
              and meta[i]["seed"] == 41 and meta[i]["prefix"] == 0, f"meta[{i}] repeat mismatch")
    check(meta[2]["seed"] == 41 and meta[2]["prefix"] == 1 and meta[2]["body_hash"] == meta[1]["body_hash"]
          and meta[2]["token_hash"] != meta[1]["token_hash"], "meta[2] prefix mutation mismatch")
    check([meta[i]["seed"] for i in range(3, 8)] == list(range(42, 47))
          and all(meta[i]["prefix"] == 0 for i in range(3, 8)), "meta[3..7] corpus seeds")
    check(len({meta[i]["body_hash"] for i in (0, 1, 3, 4, 5, 6, 7)}) == 7, "field_logs body_hash collision")
    for i in (12, 14):
        check(meta[i]["seed"] == 1214 and meta[i]["token_hash"] == meta[12]["token_hash"], f"meta[{i}] left stress")
    for i in (13, 15, 17):
        check(meta[i]["seed"] == 5417 and meta[i]["token_hash"] == meta[13]["token_hash"], f"meta[{i}] right stress")
    check(len({meta[i]["token_hash"] for i in (0, 1, 2, 3, 4, 5, 6, 7, 12, 13)}) == 10, "duplicate token_hash")
    return meta


def validate_rows(rows, meta):
    check(len(rows) == sum("reset" not in m for m in meta) * len(CAPS), "unexpected record count")
    prev, clean, lockstep, reset, pos = {c: 0 for c in CAPS}, {c: set() for c in CAPS}, set(CAPS), None, 0
    for m in meta:
        if "reset" in m:
            reset = m["reset"]
            continue
        idx, toks, lookups, batch = m["index"], m["size"], m["size"] * LOOKUPS_PER_TOKEN, {}
        for mib in CAPS:
            r = rows[pos]
            pos += 1
            check(set(r) == ROW_KEYS and all(is_uint(r[k]) for k in ROW_KEYS) and r["index"] == idx and r["mib"] == mib
                  and r["tokens"] == toks and 1 <= toks <= MAX_TOKENS, f"row ({idx},{mib}) schema")
            check(r["hits"] + r["duplicates"] + r["misses"] == lookups, f"row ({idx},{mib}) lookup sum")
            cap = (mib * MIB) // ROW_BYTES
            exp_init = 0 if idx == 0 or reset == "empty" else (min(prev[mib], WARM_MAX) if reset == "snapshot" else prev[mib])
            check(r["initial"] == exp_init and r["initial"] <= cap and r["final"] == min(cap, r["initial"] + r["misses"])
                  and r["evictions"] == r["initial"] + r["misses"] - r["final"], f"row ({idx},{mib}) bounds")
            if reset is None and r["evictions"] == 0 and m["token_hash"] in clean[mib]:
                check(r["hits"] == lookups and r["duplicates"] == 0 and r["misses"] == 0,
                      f"row ({idx},{mib}) expected exact repeat hit")
            if reset is not None or r["evictions"] > 0:
                clean[mib].clear()
            if r["evictions"] == 0:
                clean[mib].add(m["token_hash"])
            prev[mib], batch[mib] = r["final"], r
        if reset:
            lockstep = set(CAPS) if reset == "empty" else set()
        quiet = [c for c in sorted(lockstep) if batch[c]["evictions"] == 0]
        if len(quiet) > 1:
            ref = batch[quiet[0]]
            for c in quiet[1:]:
                check(all(batch[c][k] == ref[k] for k in ("hits", "duplicates", "misses", "final")),
                      f"row ({idx},{c}) diverges without eviction")
        lockstep, reset = set(quiet), None
    return rows


def decorate(r):
    cap, lk = (r["mib"] * MIB) // ROW_BYTES, r["tokens"] * LOOKUPS_PER_TOKEN
    return dict(**r, lookups=lk, hit_pct=round(100 * r["hits"] / lk, 4), duplicate_pct=round(100 * r["duplicates"] / lk, 4),
                miss_pct=round(100 * r["misses"] / lk, 4), capacity_rows=cap, capacity_mib=r["mib"],
                final_payload_mib=round(r["final"] * ROW_BYTES / MIB, 2), final_fill_pct=round(100 * r["final"] / cap, 2),
                miss_payload_mib=round(r["misses"] * ROW_BYTES / MIB, 2))


def summarize(rows, meta):
    items = [decorate(r) for r in rows]
    by_key = {(r["index"], r["mib"]): r for r in items}
    post = [m["index"] + 1 for m in meta if m.get("reset") == "snapshot"]
    return dict(
        notes=NOTES,
        snapshot_limit=dict(max_bytes=SNAP_LIMIT, metadata_bytes=SNAP_META, record_bytes=RECORD_BYTES,
                            max_rows=WARM_MAX, max_payload_mib=round(WARM_MAX * ROW_BYTES / MIB, 2)),
        capacities={str(c): dict(
            mib=c, rows=(c * MIB) // ROW_BYTES,
            peak_rows=max(r["final"] for r in items if r["mib"] == c),
            peak_payload_mib=round(max(r["final"] for r in items if r["mib"] == c) * ROW_BYTES / MIB, 2),
            total_misses=sum(r["misses"] for r in items if r["mib"] == c),
            total_evictions=sum(r["evictions"] for r in items if r["mib"] == c)) for c in CAPS},
        highlights=dict(
            prefix_change=[by_key[(2, c)] for c in CAPS],
            corpus_changes={str(i): [by_key[(i, c)] for c in CAPS] for i in range(3, 8)},
            repeats={str(i): [by_key[(i, c)] for c in CAPS] for i in (8, 14, 15)},
            post_snapshot={str(i): [by_key[(i, c)] for c in CAPS] for i in post}),
        rows=items,
    )


def compare_traces(ref_rows, cand_rows, meta):
    post = {m["index"] + 1 for m in meta if m.get("reset") == "snapshot"}
    diffs = []
    for ref, cand in zip(ref_rows, cand_rows):
        if ref["index"] not in post:
            check(ref == cand, f"difference outside post-snapshot frames at ({ref['index']},{ref['mib']})")
            continue
        lk = ref["tokens"] * LOOKUPS_PER_TOKEN
        diffs.append(dict(index=ref["index"], mib=ref["mib"], changed=(ref != cand), delta=dict(
            hits=cand["hits"] - ref["hits"], duplicates=cand["duplicates"] - ref["duplicates"],
            misses=cand["misses"] - ref["misses"], final=cand["final"] - ref["final"],
            evictions=cand["evictions"] - ref["evictions"],
            miss_pct=round(100 * (cand["misses"] - ref["misses"]) / lk, 4))))
    return dict(allowed_diff_indices=sorted(post), non_snapshot_identical=True,
                any_post_snapshot_change=any(d["changed"] for d in diffs), post_snapshot_diffs=diffs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--compare", type=Path, help="Alternate replay JSONL to compare against p17trace17.jsonl")
    args = p.parse_args()
    meta = validate_meta(read_jsonl(args.root / META_NAME))
    rows = validate_rows(read_jsonl(args.root / TRACE_NAME), meta)
    out = summarize(rows, meta)
    if args.compare is not None:
        cand_path = args.compare if args.compare.is_absolute() else args.root / args.compare
        out["comparison"] = compare_traces(rows, validate_rows(read_jsonl(cand_path), meta), meta)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (AuditError, ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit("egtrace17 failed - " + (str(exc) if isinstance(exc, AuditError) else type(exc).__name__))
