"""Run python3 -B egtrace17_test.py next to egtrace17.py."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import egtrace17 as eg


def dump_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class EgTrace17Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = eg.HERE
        cls.meta = eg.read_jsonl(cls.data_dir / eg.META_NAME)
        cls.rows = eg.read_jsonl(cls.data_dir / eg.TRACE_NAME)

    def fresh(self):
        return copy.deepcopy(self.meta), copy.deepcopy(self.rows)

    def test_real_trace_summary(self):
        meta = eg.validate_meta(copy.deepcopy(self.meta))
        rows = eg.validate_rows(copy.deepcopy(self.rows), meta)
        report = eg.summarize(rows, meta)
        self.assertEqual(report["snapshot_limit"]["max_rows"], 3532044)
        self.assertEqual(report["capacities"]["4096"]["total_evictions"], 0)
        self.assertGreater(report["capacities"]["2048"]["total_evictions"], 0)
        self.assertGreater(report["capacities"]["512"]["total_evictions"],
                           report["capacities"]["2048"]["total_evictions"])
        for item in report["rows"]:
            self.assertEqual(item["hits"] + item["duplicates"] + item["misses"], item["lookups"])
            self.assertAlmostEqual(item["hit_pct"] + item["duplicate_pct"] + item["miss_pct"], 100.0, places=2)
        # Prefix change (frame 2 vs 1): only 142 misses when un-evicted.
        p2 = {r["mib"]: r for r in report["highlights"]["prefix_change"]}
        self.assertEqual(p2[2048]["misses"], 142)
        self.assertEqual(p2[4096]["misses"], 142)
        self.assertEqual(p2[512]["misses"], 3006047)
        # Exact repeats without intervening eviction hit 100%.
        self.assertEqual(report["highlights"]["repeats"]["8"][2]["misses"], 0)
        self.assertEqual(report["highlights"]["repeats"]["14"][2]["misses"], 0)
        self.assertEqual(report["highlights"]["repeats"]["15"][2]["misses"], 0)
        # Post-snapshot frames are isolated and capped at WARM_MAX rows.
        for idx in ("10", "17"):
            for entry in report["highlights"]["post_snapshot"][idx]:
                self.assertEqual(entry["initial"], eg.WARM_MAX)

    def test_bad_jsonl_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.jsonl"
            for content in ("{}\n{", "{}", '{"a":1,"a":2}\n', '{"a":NaN}\n', "[1]\n", ""):
                p.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises((eg.AuditError, ValueError)):
                    eg.read_jsonl(p)

    def test_bad_meta(self):
        bad_cases = []
        m, _ = self.fresh(); m.pop(); bad_cases.append(("short", m))
        m, _ = self.fresh(); m[0]["index"] = 1; bad_cases.append(("index", m))
        m, _ = self.fresh(); m[9]["reset"] = "empty"; bad_cases.append(("reset_kind", m))
        m, _ = self.fresh(); m[0]["size"] = True; bad_cases.append(("bool_size", m))
        m, _ = self.fresh(); m[0]["body_hash"] = "A" * 64; bad_cases.append(("hex_case", m))
        m, _ = self.fresh(); m[8]["token_hash"] = m[3]["token_hash"]; bad_cases.append(("repeat_hash", m))
        m, _ = self.fresh(); m[2]["token_hash"] = m[1]["token_hash"]; bad_cases.append(("prefix_same_tok", m))
        m, _ = self.fresh(); m[2]["body_hash"] = m[3]["body_hash"]; bad_cases.append(("prefix_diff_body", m))
        m, _ = self.fresh(); m[4]["body_hash"] = m[3]["body_hash"]; bad_cases.append(("body_collision", m))
        m, _ = self.fresh(); m[12]["seed"] = 9999; bad_cases.append(("stress_seed", m))
        m, _ = self.fresh(); m[13]["token_hash"] = m[12]["token_hash"]; bad_cases.append(("tok_collision", m))
        m, _ = self.fresh(); m[10]["extra"] = 1; bad_cases.append(("extra_key", m))
        for label, meta in bad_cases:
            with self.subTest(case=label), self.assertRaises(eg.AuditError):
                eg.validate_meta(meta)

    def test_bad_rows(self):
        def mutate(fn):
            m, r = self.fresh()
            fn(r)
            return m, r

        cases = [
            ("missing_row", mutate(lambda r: r.pop())),
            ("swap_mib", mutate(lambda r: r.__setitem__(slice(0, 2), [r[1], r[0]]))),
            ("extra_key", mutate(lambda r: r[0].__setitem__("x", 0))),
            ("bool_val", mutate(lambda r: r[0].__setitem__("evictions", False))),
            ("float_val", mutate(lambda r: r[0].__setitem__("hits", float(r[0]["hits"])))),
            ("wrong_tokens", mutate(lambda r: r[0].__setitem__("tokens", 10))),
            ("sum_mismatch", mutate(lambda r: r[0].__setitem__("hits", r[0]["hits"] + 1))),
            ("bad_init_zero", mutate(lambda r: r[0].__setitem__("initial", 1))),
            ("bad_init_cont", mutate(lambda r: r[3].__setitem__("initial", r[3]["initial"] - 1))),
            ("bad_init_snap", mutate(lambda r: r[27].__setitem__("initial", r[27]["initial"] - 1))),
            ("bad_init_empty", mutate(lambda r: r[30].__setitem__("initial", 1))),
            ("bad_evictions", mutate(lambda r: r[3].__setitem__("evictions", r[3]["evictions"] + 1))),
            ("bad_final", mutate(lambda r: r[3].__setitem__("final", r[3]["final"] - 1))),
            ("repeat_miss", mutate(lambda r: (
                r[26].update(hits=r[26]["hits"] - 1, misses=1, final=r[26]["final"] + 1)))),
            ("diverge_no_evict", mutate(lambda r: (
                r[2].update(hits=r[2]["hits"] - 1, misses=r[2]["misses"] + 1, final=r[2]["final"] + 1)))),
        ]
        for label, (meta, rows) in cases:
            with self.subTest(case=label), self.assertRaises(eg.AuditError):
                eg.validate_rows(rows, meta)

    def test_compare_post_snapshot_only(self):
        meta, ref = self.fresh()
        same = eg.compare_traces(ref, copy.deepcopy(ref), meta)
        self.assertEqual(same["allowed_diff_indices"], [10, 17])
        self.assertTrue(same["non_snapshot_identical"])
        self.assertFalse(same["any_post_snapshot_change"])

        # Valid alternate warm_slots17 policy changing frame 10 (index=10, mib=4096) and 17 (index=17, mib=2048).
        cand = copy.deepcopy(ref)
        for row in cand:
            if (row["index"], row["mib"]) == (10, 4096):
                row["hits"] += 1000
                row["misses"] -= 1000
                row["final"] -= 1000
            if (row["index"], row["mib"]) == (17, 2048):
                row["hits"] -= 500
                row["misses"] += 500
                row["final"] += 500
        eg.validate_rows(cand, meta)
        diff = eg.compare_traces(ref, cand, meta)
        self.assertTrue(diff["non_snapshot_identical"])
        self.assertTrue(diff["any_post_snapshot_change"])
        deltas = {(d["index"], d["mib"]): d for d in diff["post_snapshot_diffs"]}
        self.assertEqual(deltas[(10, 4096)]["delta"]["misses"], -1000)
        self.assertEqual(deltas[(17, 2048)]["delta"]["misses"], 500)
        self.assertFalse(deltas[(10, 512)]["changed"])

        # Any pre-restart change (index 8) or post-empty-reset change (index 12) must fail.
        for target_idx in (8, 12):
            bad = copy.deepcopy(ref)
            for row in bad:
                if (row["index"], row["mib"]) == (target_idx, 512):
                    row["hits"] += 10
                    row["misses"] -= 10
                    row["evictions"] -= 10
            eg.validate_rows(bad, meta)
            with self.subTest(idx=target_idx), self.assertRaises(eg.AuditError):
                eg.compare_traces(ref, bad, meta)

    def test_cli_root_and_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump_jsonl(root / eg.META_NAME, self.meta)
            dump_jsonl(root / eg.TRACE_NAME, self.rows)
            alt = copy.deepcopy(self.rows)
            for row in alt:
                if (row["index"], row["mib"]) == (10, 2048):
                    row["hits"] -= 200
                    row["misses"] += 200
                    row["final"] += 200
            alt_path = root / "alt.jsonl"
            dump_jsonl(alt_path, alt)
            argv = ["egtrace17.py", "--root", str(root), "--compare", "alt.jsonl"]
            with patch.object(eg.sys, "argv", argv), patch.object(eg.sys, "stdout", new_callable=io.StringIO) as out:
                eg.main()
            parsed = json.loads(out.getvalue())
            self.assertTrue(parsed["comparison"]["any_post_snapshot_change"])
            self.assertEqual(parsed["comparison"]["allowed_diff_indices"], [10, 17])


if __name__ == "__main__":
    unittest.main()
