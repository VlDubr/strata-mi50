#!/usr/bin/env python3
"""Validate and summarize offline repo-corpus Engram replay traces (--cycle).

For each prefix under --root (default: script directory), reads:
  - <prefix>-meta.jsonl
  - <prefix>.jsonl (512, 2048, 4096 MiB interleaved in one file)
  - <prefix>-recent.jsonl (optional --recent17 replay against the same metadata)
  - <prefix>-keep.jsonl (optional experimental eviction-aware history)
  - <prefix>-size.jsonl (--footprint17 exact distinct keys, optional)

Expects the cycle shape from tools/mi50_engram_corpus17.py emit --cycle:
  D distinct documents (prefix=0), D new-header repeats (prefix=1),
  one warm snapshot reset, and one warm_repeat of the last repeat (doc=D-1).
All counts are conditional offline replay metrics, not real SSD measurements.
"""
import argparse, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAPS = (512, 2048, 4096)
MIB, ROW_BYTES, RECORD_BYTES, SNAP_META, SNAP_LIMIT = 1024**2, 144, 152, 152, 512 * 1024**2
WARM_MAX = (SNAP_LIMIT - SNAP_META) // RECORD_BYTES
LOOKUPS_PER_TOKEN, DOC_TOKENS, MAX_TOKENS = 48, 262040, 262144
MAX_DOCUMENTS, MAX_FRAMES, MAX_CORPUS_BYTES = 24, 64, 12 << 20
PREFIX_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
HEX40, HEX64 = re.compile(r"[a-f0-9]{40}"), re.compile(r"[a-f0-9]{64}")
ROW_KEYS = frozenset(("mib", "index", "tokens", "initial", "hits", "duplicates", "misses", "final", "evictions"))
FRAME_KEYS = frozenset(("index", "source", "size", "documents", "corpus_hash", "corpus_files",
                        "corpus_bytes", "role", "doc", "prefix", "body_hash", "token_hash"))
RESET_KEYS = frozenset(("index", "reset"))
NOTES = [
    "Conditional offline model: mi50_engram_trace17.cpp stores a 1-byte placeholder per 144-byte IQ4_NL row and reads no table data.",
    "Counts assume serial 3,072-token batches where each Engram layer finishes cache inserts before the next layer starts.",
    "Modelled misses, inserts (= misses), evictions, and logical payload MiB are not real SSD I/O, latency, bandwidth, or NAND wear.",
    "hits, duplicates, and misses are disjoint and sum to tokens * 48 (2 tables * 3 n-gram orders * 8 heads).",
    "Snapshot cap is 512 MiB (120B header, 8B key/record, 32B digest): max 3,532,044 rows (485.05 MiB payload).",
]


class AuditError(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise AuditError(reason)


def is_uint(v):
    return type(v) is int and v >= 0


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def check_hex(val, rx, label):
    check(type(val) is str and rx.fullmatch(val) is not None, f"invalid {label}")


def check_prefix(prefix):
    check(type(prefix) is str and PREFIX_RE.fullmatch(prefix) is not None and ".." not in prefix,
          "invalid prefix name")
    return prefix


def read_jsonl(path, label=None):
    tag = label or path.name
    def bad(_):
        raise AuditError(f"{tag}: non-finite JSON number")
    text = path.read_text(encoding="utf-8-sig")
    check(text.endswith("\n"), f"{tag}: missing final newline")
    rows = [json.loads(line, object_pairs_hook=unique, parse_constant=bad) for line in text.splitlines()]
    check(bool(rows) and all(type(r) is dict for r in rows), f"{tag}: expected JSON object lines")
    return rows


def validate_meta(meta, *, expected_size=DOC_TOKENS, expected_commit=None,
                  expected_corpus_hash=None, expected_corpus_files=None, expected_corpus_bytes=None):
    check(isinstance(meta, list) and 4 <= len(meta) <= MAX_FRAMES and (len(meta) - 2) % 2 == 0,
          "meta length does not match cycle shape (2*D+2)")
    docs = (len(meta) - 2) // 2
    check(1 <= docs <= MAX_DOCUMENTS, "documents count out of range")
    check([m.get("index") for m in meta] == list(range(len(meta))), "meta index sequence")

    snap_idx, warm_idx = 2 * docs, 2 * docs + 1
    first = meta[0]
    has_commit = "commit" in first
    req_keys = FRAME_KEYS | ({"commit"} if has_commit else set())
    check(set(first) == req_keys, "meta[0] schema")
    check(first["source"] == "repo_corpus", "meta[0] source")
    check(is_uint(first["size"]) and 1 <= first["size"] <= MAX_TOKENS, "meta[0] size")
    if expected_size is not None:
        check(first["size"] == expected_size, "meta[0] unexpected token size")
    check(is_uint(first["documents"]) and first["documents"] == docs, "meta[0] documents mismatch")
    check_hex(first["corpus_hash"], HEX64, "meta[0].corpus_hash")
    check(is_uint(first["corpus_files"]) and first["corpus_files"] >= 1, "meta[0] corpus_files")
    check(is_uint(first["corpus_bytes"]) and 1 <= first["corpus_bytes"] <= MAX_CORPUS_BYTES, "meta[0] corpus_bytes")
    if has_commit:
        check_hex(first["commit"], HEX40, "meta[0].commit")

    if expected_commit is not None:
        check_hex(expected_commit, HEX40, "expected_commit")
        check(has_commit and first["commit"] == expected_commit, "commit SHA mismatch")
    if expected_corpus_hash is not None:
        check_hex(expected_corpus_hash, HEX64, "expected_corpus_hash")
        check(first["corpus_hash"] == expected_corpus_hash, "corpus_hash mismatch")
    if expected_corpus_files is not None:
        check(first["corpus_files"] == expected_corpus_files, "corpus_files mismatch")
    if expected_corpus_bytes is not None:
        check(first["corpus_bytes"] == expected_corpus_bytes, "corpus_bytes mismatch")

    common_keys = ("source", "size", "documents", "corpus_hash", "corpus_files", "corpus_bytes") + (
        ("commit",) if has_commit else ())
    for i, m in enumerate(meta):
        if i == snap_idx:
            check(set(m) == RESET_KEYS and m["reset"] == "snapshot", f"meta[{i}] snapshot reset schema")
            continue
        check(set(m) == req_keys, f"meta[{i}] frame schema")
        check(all(m[k] == first[k] for k in common_keys), f"meta[{i}] corpus metadata drift")
        check(is_uint(m["doc"]) and is_uint(m["prefix"]), f"meta[{i}] doc/prefix types")
        check_hex(m["body_hash"], HEX64, f"meta[{i}].body_hash")
        check_hex(m["token_hash"], HEX64, f"meta[{i}].token_hash")
        if i < docs:
            check(m["role"] == "document" and m["doc"] == i and m["prefix"] == 0, f"meta[{i}] document role/doc/prefix")
        elif i < snap_idx:
            check(m["role"] == "repeat" and m["doc"] == i - docs and m["prefix"] == 1, f"meta[{i}] repeat role/doc/prefix")
        else:
            check(i == warm_idx and m["role"] == "warm_repeat" and m["doc"] == docs - 1 and m["prefix"] == 1,
                  f"meta[{i}] warm_repeat role/doc/prefix")

    doc_bodies = [meta[d]["body_hash"] for d in range(docs)]
    check(len(set(doc_bodies)) == docs, "duplicate body_hash across first-half documents")
    for d in range(docs):
        check(meta[docs + d]["body_hash"] == meta[d]["body_hash"], f"repeat doc {d} body_hash mismatch")
        check(meta[docs + d]["token_hash"] != meta[d]["token_hash"], f"repeat doc {d} did not change header")
    pre_toks = [meta[i]["token_hash"] for i in range(snap_idx)]
    check(len(set(pre_toks)) == snap_idx, "duplicate token_hash across pre-snapshot frames")
    check(meta[warm_idx]["body_hash"] == meta[snap_idx - 1]["body_hash"]
          and meta[warm_idx]["token_hash"] == meta[snap_idx - 1]["token_hash"],
          "warm_repeat hash mismatch against last repeat")
    return meta


def validate_rows(rows, meta):
    non_reset = [m for m in meta if "reset" not in m]
    check(len(rows) == len(non_reset) * len(CAPS), "unexpected trace row count")
    prev = {c: 0 for c in CAPS}
    clean = {c: set() for c in CAPS}
    pre_misses = {c: 0 for c in CAPS}
    pre_evicts = {c: 0 for c in CAPS}
    lockstep = set(CAPS)
    reset, pos = None, 0

    for m in meta:
        if "reset" in m:
            for c in CAPS:
                if pre_evicts[c] == 0:
                    check(prev[c] == pre_misses[c], f"pre-snapshot no-eviction accounting mismatch at {c} MiB")
            reset = m["reset"]
            continue

        idx, toks = m["index"], m["size"]
        lookups = toks * LOOKUPS_PER_TOKEN
        batch = {}
        if reset == "snapshot":
            for c in CAPS:
                if prev[c] > WARM_MAX:
                    clean[c].clear()
                    lockstep.discard(c)

        for mib in CAPS:
            r = rows[pos]
            pos += 1
            check(set(r) == ROW_KEYS and all(is_uint(r[k]) for k in ROW_KEYS)
                  and r["index"] == idx and r["mib"] == mib and r["tokens"] == toks,
                  f"row ({idx},{mib}) schema")
            check(r["hits"] + r["duplicates"] + r["misses"] == lookups, f"row ({idx},{mib}) lookup sum")
            check(r["misses"] > 0 or r["duplicates"] == 0, f"row ({idx},{mib}) duplicates without misses")
            cap = (mib * MIB) // ROW_BYTES
            exp_init = 0 if idx == 0 else (min(prev[mib], WARM_MAX) if reset == "snapshot" else prev[mib])
            check(r["initial"] == exp_init and r["initial"] <= cap, f"row ({idx},{mib}) initial bounds")
            if r["initial"] == 0:
                check(r["misses"] >= 2, f"row ({idx},{mib}) cold cache must miss both layers")
            check(r["final"] == min(cap, r["initial"] + r["misses"])
                  and r["evictions"] == r["initial"] + r["misses"] - r["final"],
                  f"row ({idx},{mib}) capacity/eviction accounting")
            if r["evictions"] == 0:
                check(r["final"] - r["initial"] == r["misses"], f"row ({idx},{mib}) no-eviction insert accounting")
                if m["token_hash"] in clean[mib]:
                    check(r["hits"] == lookups and r["duplicates"] == 0 and r["misses"] == 0,
                          f"row ({idx},{mib}) expected exact repeat hit")
                clean[mib].add(m["token_hash"])
            else:
                check(r["final"] == cap, f"row ({idx},{mib}) eviction before full capacity")
                clean[mib].clear()
            if reset is None and m["role"] != "warm_repeat":
                pre_misses[mib] += r["misses"]
                pre_evicts[mib] += r["evictions"]
            prev[mib], batch[mib] = r["final"], r

        quiet = [c for c in sorted(lockstep) if batch[c]["evictions"] == 0]
        if len(quiet) > 1:
            ref = batch[quiet[0]]
            for c in quiet[1:]:
                check(all(batch[c][k] == ref[k] for k in ("hits", "duplicates", "misses", "final")),
                      f"row ({idx},{c}) diverges without eviction")
        if quiet:
            ref = batch[quiet[0]]
            for c in sorted(lockstep):
                if batch[c]["evictions"] > 0:
                    check(batch[c]["hits"] <= ref["hits"] and batch[c]["misses"] >= ref["misses"],
                          f"row ({idx},{c}) evicting cache outperformed quiet cache")
        lockstep, reset = set(quiet), None
    return rows


def decorate(r):
    cap = (r["mib"] * MIB) // ROW_BYTES
    lk = r["tokens"] * LOOKUPS_PER_TOKEN
    return dict(
        mib=r["mib"], index=r["index"], tokens=r["tokens"], lookups=lk,
        initial=r["initial"], hits=r["hits"], duplicates=r["duplicates"],
        misses=r["misses"], inserts=r["misses"], final=r["final"], evictions=r["evictions"],
        hit_pct=round(100 * r["hits"] / lk, 4),
        duplicate_pct=round(100 * r["duplicates"] / lk, 4),
        miss_pct=round(100 * r["misses"] / lk, 4),
        final_payload_mib=round(r["final"] * ROW_BYTES / MIB, 2),
        final_fill_pct=round(100 * r["final"] / cap, 2),
        miss_payload_mib=round(r["misses"] * ROW_BYTES / MIB, 2),
    )


def delta_metrics(a, b):
    return dict(
        hits=b["hits"] - a["hits"],
        duplicates=b["duplicates"] - a["duplicates"],
        misses=b["misses"] - a["misses"],
        inserts=b["inserts"] - a["inserts"],
        evictions=b["evictions"] - a["evictions"],
        hit_pct=round(b["hit_pct"] - a["hit_pct"], 4),
        miss_pct=round(b["miss_pct"] - a["miss_pct"], 4),
        miss_payload_mib=round((b["misses"] - a["misses"]) * ROW_BYTES / MIB, 2),
    )


def aggregate(items, mib):
    cap = (mib * MIB) // ROW_BYTES
    toks = sum(x["tokens"] for x in items)
    lk = sum(x["lookups"] for x in items)
    hits = sum(x["hits"] for x in items)
    dups = sum(x["duplicates"] for x in items)
    misses = sum(x["misses"] for x in items)
    evicts = sum(x["evictions"] for x in items)
    start_rows, end_rows = items[0]["initial"], items[-1]["final"]
    return dict(
        frames=len(items), tokens=toks, lookups=lk,
        hits=hits, duplicates=dups, misses=misses, inserts=misses, evictions=evicts,
        hit_pct=round(100 * hits / lk, 4),
        duplicate_pct=round(100 * dups / lk, 4),
        miss_pct=round(100 * misses / lk, 4),
        miss_payload_mib=round(misses * ROW_BYTES / MIB, 2),
        start_rows=start_rows, end_rows=end_rows,
        end_fill_pct=round(100 * end_rows / cap, 2),
        net_rows=end_rows - start_rows,
    )


def compare_recent(ref_rows, cand_rows, meta):
    validate_rows(cand_rows, meta)
    post_idx, pre_idx = len(meta) - 1, len(meta) - 3
    pre_final = {r["mib"]: r["final"] for r in ref_rows if r["index"] == pre_idx}
    caps = {}
    for ref, cand in zip(ref_rows, cand_rows):
        if ref["index"] != post_idx:
            check(ref == cand, f"recent differs before snapshot at ({ref['index']},{ref['mib']})")
            continue
        if pre_final[ref["mib"]] <= WARM_MAX:
            check(ref == cand, f"recent differs without snapshot truncation at ({ref['index']},{ref['mib']})")
        b_dec, r_dec = decorate(ref), decorate(cand)
        caps[str(ref["mib"])] = dict(
            changed=(ref != cand), baseline=b_dec, recent=r_dec, delta=delta_metrics(b_dec, r_dec))
    return dict(
        allowed_diff_index=post_idx,
        non_snapshot_identical=True,
        any_post_snapshot_change=any(v["changed"] for v in caps.values()),
        capacities=caps,
    )


def validate_shared(entries):
    check(bool(entries), "no prefixes supplied")
    _, meta0, _ = entries[0]
    head_keys = ("source", "size", "corpus_hash", "corpus_files", "corpus_bytes")
    commit0 = meta0[0].get("commit")
    for prefix, meta, _ in entries[1:]:
        check(all(meta[0][k] == meta0[0][k] for k in head_keys) and meta[0].get("commit") == commit0,
              f"prefix {prefix}: corpus identity/SHA mismatch across sizes D")

    indexed = []
    for prefix, meta, rows in entries:
        docs = meta[0]["documents"]
        by_key = {(r["index"], r["mib"]): r for r in rows}
        indexed.append((prefix, docs, meta, by_key))

    for i in range(len(indexed)):
        p_a, d_a, m_a, r_a = indexed[i]
        for j in range(i + 1, len(indexed)):
            p_b, d_b, m_b, r_b = indexed[j]
            shared = min(d_a, d_b)
            for d in range(shared):
                check(m_a[d]["body_hash"] == m_b[d]["body_hash"]
                      and m_a[d]["token_hash"] == m_b[d]["token_hash"],
                      f"shared first-half doc {d} mismatch between {p_a} and {p_b}")
                check(m_a[d_a + d]["body_hash"] == m_b[d_b + d]["body_hash"]
                      and m_a[d_a + d]["token_hash"] == m_b[d_b + d]["token_hash"],
                      f"shared repeat doc {d} mismatch between {p_a} and {p_b}")
            row_limit = 2 * shared if d_a == d_b else shared
            for idx in range(row_limit):
                for mib in CAPS:
                    check(r_a[(idx, mib)] == r_b[(idx, mib)],
                          f"shared trace divergence at ({idx},{mib}) between {p_a} and {p_b}")

    return dict(
        prefixes=[p for p, _, _ in entries],
        documents_d=[m[0]["documents"] for _, m, _ in entries],
        shared_prefix_docs=min(m[0]["documents"] for _, m, _ in entries),
        tokens_per_doc=meta0[0]["size"],
        corpus_hash=meta0[0]["corpus_hash"],
        corpus_files=meta0[0]["corpus_files"],
        corpus_bytes=meta0[0]["corpus_bytes"],
        commit=commit0,
    )


def summarize_run(prefix, meta, rows, recent_rows=None, *, include_documents=True):
    docs = meta[0]["documents"]
    snap_idx, warm_idx = 2 * docs, 2 * docs + 1
    items = [decorate(r) for r in rows]
    by_key = {(r["index"], r["mib"]): r for r in items}
    recent_cmp = compare_recent(rows, recent_rows, meta) if recent_rows is not None else None

    capacities = {}
    for mib in CAPS:
        cap = (mib * MIB) // ROW_BYTES
        first_half = [by_key[(i, mib)] for i in range(docs)]
        second_half = [by_key[(docs + i, mib)] for i in range(docs)]
        before = by_key[(snap_idx - 1, mib)]
        after = by_key[(warm_idx, mib)]
        all_cap = first_half + second_half + [after]
        peak = max(x["final"] for x in all_cap)
        snap = dict(
            doc=docs - 1,
            before_index=snap_idx - 1,
            after_index=warm_idx,
            retained_rows=after["initial"],
            dropped_rows=before["final"] - after["initial"],
            retained_pct=round(100 * after["initial"] / before["final"], 2),
            before=before,
            after=after,
            delta_after_minus_before=delta_metrics(before, after),
        )
        if recent_cmp is not None:
            rc = recent_cmp["capacities"][str(mib)]
            snap["after_recent"] = rc["recent"]
            snap["delta_recent_minus_before"] = delta_metrics(before, rc["recent"])
            snap["delta_recent_minus_baseline"] = rc["delta"]
        capacities[str(mib)] = dict(
            mib=mib, capacity_rows=cap, peak_rows=peak,
            peak_payload_mib=round(peak * ROW_BYTES / MIB, 2),
            peak_fill_pct=round(100 * peak / cap, 2),
            first_half=aggregate(first_half, mib),
            second_half=aggregate(second_half, mib),
            pre_snapshot_total=aggregate(first_half + second_half, mib),
            all_frames_total=aggregate(all_cap, mib),
            snapshot_compare=snap,
        )

    out = dict(
        prefix=prefix,
        documents=docs,
        frames=len(meta),
        tokens_per_doc=meta[0]["size"],
        lookups_per_doc=meta[0]["size"] * LOOKUPS_PER_TOKEN,
        corpus_hash=meta[0]["corpus_hash"],
        corpus_files=meta[0]["corpus_files"],
        corpus_bytes=meta[0]["corpus_bytes"],
        commit=meta[0].get("commit"),
        recent_present=(recent_cmp is not None),
        capacities=capacities,
    )
    if recent_cmp is not None:
        out["recent"] = recent_cmp
    if include_documents:
        detail = []
        for d in range(docs):
            per_cap = {}
            for mib in CAPS:
                f_row, r_row = by_key[(d, mib)], by_key[(docs + d, mib)]
                entry = dict(first=f_row, repeat=r_row, delta_repeat_minus_first=delta_metrics(f_row, r_row))
                if d == docs - 1:
                    entry["warm_repeat"] = by_key[(warm_idx, mib)]
                    if recent_cmp is not None:
                        entry["warm_repeat_recent"] = recent_cmp["capacities"][str(mib)]["recent"]
                per_cap[str(mib)] = entry
            detail.append(dict(
                doc=d, first_index=d, repeat_index=docs + d,
                body_hash=meta[d]["body_hash"],
                first_token_hash=meta[d]["token_hash"],
                repeat_token_hash=meta[docs + d]["token_hash"],
                capacities=per_cap,
            ))
        out["documents_detail"] = detail
    return out


def footprint(data, rows, meta):
    """Check exact key unions against each bounded trace up to the snapshot."""
    keys = {"tokens", "index", "lookups", "new_rows", "unique_rows"}
    docs = meta[0]["documents"]
    check(len(data) == 2 * docs + 1, "wrong number of footprint frames")
    total = 0
    by_idx = {(r["index"], r["mib"]): r for r in rows}
    for ref, row in zip((m for m in meta if "reset" not in m), data):
        check(set(row) == keys and all(is_uint(v) for v in row.values()), "invalid footprint")
        idx = ref["index"]
        after = ref["role"] == "warm_repeat"
        if after:
            total = 0  # footprint starts over at either reset, without a warm import
        added = row["new_rows"]
        total += added
        check(row["tokens"] == ref["size"] and idx == row["index"]
              and row["lookups"] == LOOKUPS_PER_TOKEN * ref["size"] and added <= row["lookups"]
              and 2 <= total == row["unique_rows"] <= 768_022_850, f"invalid key union at {idx}")
        for cap in CAPS:
            live = by_idx[idx, cap]
            if after:
                check(total <= live["initial"] + live["misses"], f"warm union too large at {cap}")
            else:
                check(added <= live["misses"] and live["final"] <= total, f"impossible union at {idx}")
                if total <= (cap * MIB) // ROW_BYTES:
                    check(added == live["misses"] and total == live["final"], f"unexplained miss at {idx}")
    first, both = data[docs - 1]["unique_rows"], data[-2]["unique_rows"]
    check(total <= both, "last document larger than its union")
    return dict(first_rows=first, both_rows=both, extra_rows=both - first, last_document_rows=total,
                first_mib=round(first * ROW_BYTES / MIB, 2), both_mib=round(both * ROW_BYTES / MIB, 2))


def audit_prefixes(root, prefixes, *, include_documents=True, require_recent=False, require_keep=False,
                   require_size=False,
                   expected_commit=None, expected_corpus_hash=None,
                   expected_corpus_files=None, expected_corpus_bytes=None):
    check(bool(prefixes), "at least one prefix is required")
    seen = set()
    validated = []
    summaries = []
    for raw in prefixes:
        prefix = check_prefix(raw)
        check(prefix not in seen, f"duplicate prefix: {prefix}")
        seen.add(prefix)
        meta_name, trace_name, recent_name = f"{prefix}-meta.jsonl", f"{prefix}.jsonl", f"{prefix}-recent.jsonl"
        meta = validate_meta(
            read_jsonl(root / meta_name, meta_name),
            expected_commit=expected_commit,
            expected_corpus_hash=expected_corpus_hash,
            expected_corpus_files=expected_corpus_files,
            expected_corpus_bytes=expected_corpus_bytes,
        )
        rows = validate_rows(read_jsonl(root / trace_name, trace_name), meta)
        recent_path = root / recent_name
        recent_rows = None
        if recent_path.exists():
            recent_rows = read_jsonl(recent_path, recent_name)
        elif require_recent:
            raise AuditError(f"missing required {recent_name}")
        validated.append((prefix, meta, rows))
        run = summarize_run(prefix, meta, rows, recent_rows, include_documents=include_documents)
        keep_name = f"{prefix}-keep.jsonl"
        if (root / keep_name).exists():
            kept = compare_recent(rows, read_jsonl(root / keep_name, keep_name), meta)
            for key, result in kept["capacities"].items():
                snap = run["capacities"][key]["snapshot_compare"]
                snap["after_keep"] = result["recent"]
        elif require_keep:
            raise AuditError(f"missing required {keep_name}")
        size_name = f"{prefix}-size.jsonl"
        if (root / size_name).is_file():
            run["footprint"] = footprint(read_jsonl(root / size_name, size_name), rows, meta)
        elif require_size:
            raise AuditError(f"missing required {size_name}")
        summaries.append(run)

    shared = validate_shared(validated)
    return dict(
        notes=NOTES,
        snapshot_limit=dict(max_bytes=SNAP_LIMIT, metadata_bytes=SNAP_META, record_bytes=RECORD_BYTES,
                            max_rows=WARM_MAX, max_payload_mib=round(WARM_MAX * ROW_BYTES / MIB, 2)),
        shared_inputs=shared,
        runs=summaries,
    )


def table(out):
    yield "docs  MiB    pass1      pass2     pass2%   peak_MiB    CLOCK   recent     keep"
    for run in out["runs"]:
        if "footprint" in run:
            yield f"{run['documents']} docs " + " ".join(f"{k}={v}" for k, v in run["footprint"].items())
        for cap in run["capacities"].values():
            a, b = cap["first_half"], cap["second_half"]
            snap = cap["snapshot_compare"]
            side = [str(snap.get(x, {}).get("misses", "-")) for x in ("after", "after_recent", "after_keep")]
            yield (f"{run['documents']:4} {cap['mib']:4} {a['misses']:10} {b['misses']:10} "
                   f"{b['miss_pct']:9.4f} {cap['peak_payload_mib']:9.2f} " + " ".join(x.rjust(8) for x in side))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prefixes", nargs="+", help="Trace prefix(es) under --root (e.g. p17corpusall)")
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--summary", action="store_true", help="Omit per-document breakdown")
    p.add_argument("--require-recent", action="store_true", help="Fail if <prefix>-recent.jsonl is absent")
    p.add_argument("--require-keep", action="store_true", help="Require the eviction-aware comparison")
    p.add_argument("--require-size", action="store_true", help="Require exact key unions")
    p.add_argument("--table", action="store_true", help="Print misses by pass and after restart")
    p.add_argument("--commit", help="Require matching 40-hex commit SHA in metadata")
    p.add_argument("--corpus-hash", help="Require matching 64-hex corpus_hash in metadata")
    p.add_argument("--corpus-files", type=int, help="Require matching corpus_files count")
    p.add_argument("--corpus-bytes", type=int, help="Require matching corpus_bytes size")
    args = p.parse_args(argv)
    out = audit_prefixes(
        args.root, args.prefixes,
        include_documents=not (args.summary or args.table), require_keep=args.require_keep,
        require_recent=args.require_recent, require_size=args.require_size,
        expected_commit=args.commit,
        expected_corpus_hash=args.corpus_hash,
        expected_corpus_files=args.corpus_files,
        expected_corpus_bytes=args.corpus_bytes,
    )
    if args.table:
        print(*table(out), sep="\n")
    else:
        print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (AuditError, ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit("corpora17 failed - " + (str(exc) if isinstance(exc, AuditError) else type(exc).__name__))
