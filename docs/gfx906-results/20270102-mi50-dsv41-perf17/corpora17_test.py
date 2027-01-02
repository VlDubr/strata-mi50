#!/usr/bin/env python3
"""Offline stdlib unit tests for corpora17.py. Run: python3 -B corpora17_test.py -v"""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import corpora17 as c17

SERVER_COMMIT = "5b6973afd7eec0efb0423f82b47ee3f454760936"
SERVER_CORPUS_HASH = "4112921125aa16a54dbc178189b82b86331854a4d235f88dce6b620efc766a23"
SERVER_FILES = 921
SERVER_BYTES = 12582615


def h64(tag):
    return hashlib.sha256(tag.encode("ascii")).hexdigest()


def dump_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def synth_cycle(docs, *, commit=SERVER_COMMIT, corpus_hash=SERVER_CORPUS_HASH,
                corpus_files=SERVER_FILES, corpus_bytes=SERVER_BYTES,
                doc_misses=2_400_000, repeat_quiet_misses=150, recent_delta=None):
    """Build deterministic, valid --cycle metadata + baseline (and optional recent) rows."""
    size = c17.DOC_TOKENS
    lookups = size * c17.LOOKUPS_PER_TOKEN
    base = dict(source="repo_corpus", size=size, documents=docs, corpus_hash=corpus_hash,
                corpus_files=corpus_files, corpus_bytes=corpus_bytes)
    if commit is not None:
        base["commit"] = commit

    meta = []
    for d in range(docs):
        meta.append(dict(base, index=d, role="document", doc=d, prefix=0,
                         body_hash=h64(f"body-{d}"), token_hash=h64(f"tok-0-{d}")))
    for d in range(docs):
        meta.append(dict(base, index=docs + d, role="repeat", doc=d, prefix=1,
                         body_hash=h64(f"body-{d}"), token_hash=h64(f"tok-1-{d}")))
    meta.append({"reset": "snapshot", "index": 2 * docs})
    meta.append(dict(base, index=2 * docs + 1, role="warm_repeat", doc=docs - 1, prefix=1,
                     body_hash=h64(f"body-{docs - 1}"), token_hash=h64(f"tok-1-{docs - 1}")))

    def simulate(recent_map):
        prev = {c: 0 for c in c17.CAPS}
        evicted_ever = {c: False for c in c17.CAPS}
        rows = []
        reset = None
        for m in meta:
            if "reset" in m:
                reset = m["reset"]
                continue
            idx, role, doc = m["index"], m["role"], m["doc"]
            # Choose deterministic base misses for quiet caches.
            if role == "document":
                quiet_m = doc_misses - doc * 50_000
                quiet_d = 40_000
            elif role == "repeat":
                quiet_m = repeat_quiet_misses
                quiet_d = 10
            else:
                quiet_m = None
                quiet_d = None

            for mib in c17.CAPS:
                cap = (mib * c17.MIB) // c17.ROW_BYTES
                init = 0 if idx == 0 else (min(prev[mib], c17.WARM_MAX) if reset == "snapshot" else prev[mib])
                if role == "warm_repeat":
                    if prev[mib] <= c17.WARM_MAX and not evicted_ever[mib]:
                        misses, dups = 0, 0
                    else:
                        base_m = 2_000_000 if mib == 512 else (900_000 if mib == 2048 else 1_600_000)
                        delta = (recent_map or {}).get(mib, 0)
                        misses, dups = max(1, base_m + delta), 50_000
                else:
                    will_evict = evicted_ever[mib] or (init + quiet_m > cap)
                    if not will_evict:
                        misses, dups = quiet_m, quiet_d
                    else:
                        # Evicting cache misses more than a quiet cache.
                        extra = 400_000 if role == "document" else 2_200_000
                        misses = quiet_m + extra
                        dups = quiet_d + 20_000
                hits = lookups - misses - dups
                final = min(cap, init + misses)
                evicts = init + misses - final
                if evicts > 0:
                    evicted_ever[mib] = True
                rows.append(dict(mib=mib, index=idx, tokens=size, initial=init,
                                 hits=hits, duplicates=dups, misses=misses,
                                 final=final, evictions=evicts))
                prev[mib] = final
            reset = None
        return rows

    base_rows = simulate(None)
    recent_rows = simulate(recent_delta) if recent_delta is not None else None
    return meta, base_rows, recent_rows


class Corpora17Tests(unittest.TestCase):
    def test_cycle_summary_halves_snapshot_and_recent(self):
        meta, rows, recent = synth_cycle(6, recent_delta={512: -50_000, 2048: -300_000, 4096: -900_000})
        c17.validate_meta(meta, expected_commit=SERVER_COMMIT, expected_corpus_hash=SERVER_CORPUS_HASH,
                          expected_corpus_files=SERVER_FILES, expected_corpus_bytes=SERVER_BYTES)
        c17.validate_rows(rows, meta)
        rep = c17.summarize_run("p17corpus6", meta, rows, recent)

        self.assertEqual(rep["documents"], 6)
        self.assertEqual(rep["frames"], 14)
        self.assertTrue(rep["recent_present"])
        self.assertTrue(rep["recent"]["non_snapshot_identical"])
        self.assertTrue(rep["recent"]["any_post_snapshot_change"])
        self.assertEqual(rep["recent"]["allowed_diff_index"], 13)
        self.assertEqual(len(rep["documents_detail"]), 6)

        c4096 = rep["capacities"]["4096"]
        self.assertEqual(c4096["first_half"]["frames"], 6)
        self.assertEqual(c4096["second_half"]["frames"], 6)
        self.assertEqual(c4096["first_half"]["evictions"], 0)
        self.assertEqual(c4096["second_half"]["evictions"], 0)
        self.assertEqual(c4096["first_half"]["inserts"], c4096["first_half"]["misses"])
        self.assertEqual(c4096["first_half"]["net_rows"], c4096["first_half"]["misses"])
        self.assertEqual(c4096["second_half"]["misses"], 6 * 150)
        self.assertEqual(c4096["pre_snapshot_total"]["misses"],
                         c4096["first_half"]["misses"] + c4096["second_half"]["misses"])
        self.assertEqual(c4096["snapshot_compare"]["retained_rows"], c17.WARM_MAX)
        self.assertEqual(c4096["snapshot_compare"]["delta_recent_minus_baseline"]["misses"], -900_000)
        self.assertGreater(c4096["snapshot_compare"]["delta_recent_minus_baseline"]["hit_pct"], 0)
        self.assertGreater(rep["capacities"]["512"]["first_half"]["evictions"], 0)
        self.assertEqual(rep["capacities"]["512"]["peak_rows"], (512 * c17.MIB) // c17.ROW_BYTES)

    def test_no_truncation_snapshot_exact_repeat_and_recent_lock(self):
        # D=1 with 2.4M unique rows stays <= WARM_MAX (3,532,044), so snapshot keeps every row.
        meta, rows, recent = synth_cycle(1, doc_misses=2_400_000, recent_delta={512: 0, 2048: 0, 4096: 0})
        c17.validate_meta(meta)
        c17.validate_rows(rows, meta)
        cmp = c17.compare_recent(rows, recent, meta)
        self.assertFalse(cmp["any_post_snapshot_change"])
        # Warm repeat must have 0 misses when snapshot did not truncate and no eviction occurred.
        bad = copy.deepcopy(rows)
        for r in bad:
            if (r["index"], r["mib"]) == (3, 4096):
                r["hits"] -= 1
                r["misses"] += 1
                r["final"] += 1
        with self.assertRaises(c17.AuditError):
            c17.validate_rows(bad, meta)

    def test_bad_meta_rejected(self):
        base_meta, _, _ = synth_cycle(3)
        cases = []
        m = copy.deepcopy(base_meta); m.pop(); cases.append(("odd_len", m))
        m = copy.deepcopy(base_meta); m[0]["index"] = 1; cases.append(("bad_index", m))
        m = copy.deepcopy(base_meta); m[6]["reset"] = "empty"; cases.append(("bad_reset", m))
        m = copy.deepcopy(base_meta); m[0]["size"] = 131072; cases.append(("wrong_size", m))
        m = copy.deepcopy(base_meta); m[0]["documents"] = 4; cases.append(("wrong_docs", m))
        m = copy.deepcopy(base_meta); m[0]["commit"] = "Z" * 40; cases.append(("bad_commit", m))
        m = copy.deepcopy(base_meta); m[2]["commit"] = "0" * 40; cases.append(("commit_drift", m))
        m = copy.deepcopy(base_meta); del m[2]["commit"]; cases.append(("commit_missing_mid", m))
        m = copy.deepcopy(base_meta); m[1]["body_hash"] = m[0]["body_hash"]; cases.append(("dup_body", m))
        m = copy.deepcopy(base_meta); m[3]["body_hash"] = m[1]["body_hash"]; cases.append(("repeat_body", m))
        m = copy.deepcopy(base_meta); m[3]["token_hash"] = m[0]["token_hash"]; cases.append(("repeat_same_hdr", m))
        m = copy.deepcopy(base_meta); m[4]["token_hash"] = m[3]["token_hash"]; cases.append(("dup_tok_hash", m))
        m = copy.deepcopy(base_meta); m[7]["token_hash"] = m[3]["token_hash"]; cases.append(("warm_wrong_doc", m))
        m = copy.deepcopy(base_meta); m[7]["doc"] = 0; cases.append(("warm_doc_idx", m))
        m = copy.deepcopy(base_meta); m[0]["path"] = "docs/a.md"; cases.append(("extra_path_key", m))
        m = copy.deepcopy(base_meta); m[0]["corpus_bytes"] = c17.MAX_CORPUS_BYTES + 1; cases.append(("oversize", m))
        for label, bad in cases:
            with self.subTest(case=label), self.assertRaises(c17.AuditError):
                c17.validate_meta(bad)

        # CLI SHA/corpus mismatch must fail.
        with self.assertRaises(c17.AuditError):
            c17.validate_meta(base_meta, expected_commit="a" * 40)
        with self.assertRaises(c17.AuditError):
            c17.validate_meta(base_meta, expected_corpus_hash="b" * 64)
        with self.assertRaises(c17.AuditError):
            c17.validate_meta(base_meta, expected_corpus_files=920)
        with self.assertRaises(c17.AuditError):
            c17.validate_meta(base_meta, expected_corpus_bytes=123)

    def test_bad_rows_and_accounting_rejected(self):
        meta, rows, _ = synth_cycle(3)

        def mutate(fn):
            r = copy.deepcopy(rows)
            fn(r)
            return r

        cases = [
            ("missing_row", mutate(lambda r: r.pop())),
            ("swap_mib", mutate(lambda r: r.__setitem__(slice(0, 2), [r[1], r[0]]))),
            ("bool_val", mutate(lambda r: r[0].__setitem__("evictions", False))),
            ("sum_mismatch", mutate(lambda r: r[0].__setitem__("hits", r[0]["hits"] + 1))),
            ("dup_no_miss", mutate(lambda r: r[11].update(hits=r[11]["tokens"] * 48 - 1, duplicates=1, misses=0,
                                                          final=r[11]["initial"]))),
            ("cold_zero_miss", mutate(lambda r: r[0].update(hits=r[0]["tokens"] * 48, duplicates=0, misses=0, final=0))),
            ("bad_init_zero", mutate(lambda r: r[0].__setitem__("initial", 1))),
            ("bad_snap_init", mutate(lambda r: r[-1].__setitem__("initial", r[-1]["initial"] - 1))),
            ("bad_eviction_math", mutate(lambda r: r[3].__setitem__("evictions", r[3]["evictions"] + 1))),
            ("no_evict_diverge", mutate(lambda r: r[2].update(hits=r[2]["hits"] - 5, misses=r[2]["misses"] + 5,
                                                              final=r[2]["final"] + 5))),
            ("evict_beats_quiet", mutate(lambda r: r[3].update(hits=r[4]["hits"] + 1, misses=r[4]["misses"] - 1,
                                                               duplicates=r[4]["duplicates"],
                                                               evictions=r[3]["initial"] + (r[4]["misses"] - 1) - r[3]["final"]))),
        ]
        for label, bad in cases:
            with self.subTest(case=label), self.assertRaises(c17.AuditError):
                c17.validate_rows(bad, meta)

    def test_recent_rejects_pre_snapshot_diff(self):
        meta, rows, recent = synth_cycle(3, recent_delta={512: -1000, 2048: -2000, 4096: -3000})
        bad_recent = copy.deepcopy(recent)
        bad_recent[3]["hits"] += 10
        bad_recent[3]["misses"] -= 10
        bad_recent[3]["evictions"] -= 10
        with self.assertRaises(c17.AuditError):
            c17.compare_recent(rows, bad_recent, meta)

    def test_shared_inputs_across_sizes_d_and_cli(self):
        m2, r2, _ = synth_cycle(2)
        m5, r5, rec5 = synth_cycle(5, recent_delta={512: -10_000, 2048: -200_000, 4096: -500_000})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump_jsonl(root / "p17corpus2-meta.jsonl", m2)
            dump_jsonl(root / "p17corpus2.jsonl", r2)
            dump_jsonl(root / "p17corpusall-meta.jsonl", m5)
            dump_jsonl(root / "p17corpusall.jsonl", r5)
            dump_jsonl(root / "p17corpusall-recent.jsonl", rec5)

            argv = [
                "--root", str(root),
                "--commit", SERVER_COMMIT,
                "--corpus-hash", SERVER_CORPUS_HASH,
                "--corpus-files", str(SERVER_FILES),
                "--corpus-bytes", str(SERVER_BYTES),
                "p17corpus2", "p17corpusall",
            ]
            with patch.object(c17.sys, "stdout", new_callable=io.StringIO) as out:
                c17.main(argv)
            data = json.loads(out.getvalue())
            self.assertEqual(data["shared_inputs"]["documents_d"], [2, 5])
            self.assertEqual(data["shared_inputs"]["shared_prefix_docs"], 2)
            self.assertEqual(data["shared_inputs"]["commit"], SERVER_COMMIT)
            self.assertFalse(data["runs"][0]["recent_present"])
            self.assertTrue(data["runs"][1]["recent_present"])

            # --summary omits per-document breakdown.
            with patch.object(c17.sys, "stdout", new_callable=io.StringIO) as out:
                c17.main(["--root", str(root), "--summary", "p17corpusall"])
            brief = json.loads(out.getvalue())
            self.assertNotIn("documents_detail", brief["runs"][0])

            # --require-recent fails when a prefix lacks -recent.jsonl.
            with self.assertRaises(c17.AuditError):
                c17.audit_prefixes(root, ["p17corpus2"], require_recent=True)

            # Unsafe prefix names or duplicate prefixes must fail.
            for bad_pfx in ("../escape", "sub/name", "a\\b", ".hidden", ""):
                with self.subTest(bad_pfx=bad_pfx), self.assertRaises(c17.AuditError):
                    c17.audit_prefixes(root, [bad_pfx])
            with self.assertRaises(c17.AuditError):
                c17.audit_prefixes(root, ["p17corpus2", "p17corpus2"])

            # Divergent body/token hash or trace row across sizes D must fail.
            m5_bad = copy.deepcopy(m5)
            m5_bad[1]["body_hash"] = h64("tampered")
            m5_bad[6]["body_hash"] = h64("tampered")
            with self.assertRaises(c17.AuditError):
                c17.validate_shared([("p17corpus2", m2, r2), ("p17corpusall", m5_bad, r5)])

            r5_bad = copy.deepcopy(r5)
            for row in r5_bad:
                if row["index"] == 0:
                    row["hits"] -= 10
                    row["misses"] += 10
                    row["final"] += 10
                elif row["index"] == 1:
                    row["initial"] += 10
                    if row["mib"] == 512:
                        row["evictions"] += 10
                    else:
                        row["final"] += 10
            with self.assertRaises(c17.AuditError):
                c17.validate_shared([("p17corpus2", m2, r2), ("p17corpusall", m5, r5_bad)])

            # Mismatched commit across prefixes must fail.
            m2_other, r2_other, _ = synth_cycle(2, commit="1" * 40)
            with self.assertRaises(c17.AuditError):
                c17.validate_shared([("p17corpus2", m2_other, r2_other), ("p17corpusall", m5, r5)])

    def test_footprint_distinct_and_reset(self):
        meta, rows, _ = synth_cycle(2)
        data = []
        last = 0
        for row in rows:
            if row["mib"] != 4096:
                continue
            idx = row["index"]
            total = row["final"] if idx < 4 else 2_500_000
            data.append(dict(tokens=row["tokens"], index=idx, lookups=row["tokens"] * 48,
                             new_rows=total - last if idx < 4 else total, unique_rows=total))
            last = total
        report = c17.footprint(data, rows, meta)
        self.assertEqual(report["extra_rows"], 300)
        self.assertEqual(report["last_document_rows"], 2_500_000)
        for key in ("index", "tokens", "lookups", "unique_rows", "new_rows"):
            bad = copy.deepcopy(data)
            bad[0][key] -= 1
            with self.subTest(key=key), self.assertRaises(c17.AuditError):
                c17.footprint(bad, rows, meta)
        data[-1].update(new_rows=6_000_000, unique_rows=6_000_000)
        with self.assertRaises(c17.AuditError):
            c17.footprint(data, rows, meta)

    def test_keep_matches_before_snapshot(self):
        meta, rows, kept = synth_cycle(4, doc_misses=2_000_000, recent_delta={2048: -70_000})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump_jsonl(root / "test-meta.jsonl", meta)
            dump_jsonl(root / "test.jsonl", rows)
            with self.assertRaises(c17.AuditError):
                c17.audit_prefixes(root, ["test"], require_keep=True)
            dump_jsonl(root / "test-keep.jsonl", kept)
            report = c17.audit_prefixes(root, ["test"], require_keep=True)
            self.assertEqual(len(list(c17.table(report))), 4)
            snap = report["runs"][0]["capacities"]["2048"]["snapshot_compare"]
            self.assertEqual(snap["after_keep"]["misses"] - snap["after"]["misses"], -70_000)
            kept[0]["hits"] -= 1
            kept[0]["duplicates"] += 1
            dump_jsonl(root / "test-keep.jsonl", kept)
            with self.assertRaises(c17.AuditError):
                c17.audit_prefixes(root, ["test"])

    def test_bad_jsonl_no_commit_and_path_redaction(self):
        # Tar bundles omit commit; validate_meta accepts consistent absence and rejects --commit.
        m_tar, r_tar, _ = synth_cycle(2, commit=None)
        c17.validate_meta(m_tar)
        c17.validate_rows(r_tar, m_tar)
        rep = c17.summarize_run("p17tar", m_tar, r_tar)
        self.assertIsNone(rep["commit"])
        with self.assertRaises(c17.AuditError):
            c17.validate_meta(m_tar, expected_commit=SERVER_COMMIT)

        # D=8 where 512 and 2048 evict while 4096 stays zero-eviction.
        m8, r8, rec8 = synth_cycle(8, doc_misses=2_200_000,
                                   recent_delta={512: 0, 2048: -150_000, 4096: -700_000})
        c17.validate_meta(m8)
        c17.validate_rows(r8, m8)
        rep8 = c17.summarize_run("p17corpus8", m8, r8, rec8)
        self.assertGreater(rep8["capacities"]["2048"]["first_half"]["evictions"], 0)
        self.assertEqual(rep8["capacities"]["4096"]["pre_snapshot_total"]["evictions"], 0)
        self.assertEqual(rep8["capacities"]["4096"]["pre_snapshot_total"]["net_rows"],
                         rep8["capacities"]["4096"]["pre_snapshot_total"]["misses"])

        # Bad JSONL files and raw-path redaction on CLI errors.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "bad.jsonl"
            for content in ("{}\n{", "{}", '{"a":1,"a":2}\n', '{"a":NaN}\n', "[1]\n", ""):
                bad.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises((c17.AuditError, ValueError)):
                    c17.read_jsonl(bad, "bad.jsonl")

            # Missing files should raise OSError without leaking raw paths in __main__ message.
            with self.assertRaises(FileNotFoundError):
                c17.audit_prefixes(root, ["missingprefix"])


if __name__ == "__main__":
    unittest.main()
