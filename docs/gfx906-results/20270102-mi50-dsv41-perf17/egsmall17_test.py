"""Synthetic tests for the warm EgReader small-batch publication."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import egsmall17 as audit


def dump_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_row(threads, layers, rows_each, pause_us):
    events = 384
    if rows_each == 0:
        jobs = 0
        notify = "none"
    else:
        chunk = max(1, rows_each // (4 * threads))
        jobs = (rows_each + chunk - 1) // chunk
        notify = "one" if jobs < threads else "all"

    scale = 1.0 + (threads - 16) * 0.015
    if rows_each == 0:
        p50 = round(0.2 + 0.14 * (layers - 1), 3)
        p95 = round(p50 + 0.12, 3)
        p99 = round(p95 + 0.05, 3)
        mx = round(p99 + 0.05, 3)
        sub50 = round(p50 * 0.65, 3)
        sub95 = round(sub50 + 0.1, 3)
        first95 = p95 if layers == 1 else round(p95 - 0.05, 3)
        tail95 = round(p50 * 0.6, 3)
    else:
        base = (25.0 + 1.5 * rows_each * layers) * scale + (4.0 if pause_us else 0.0)
        p50 = round(base, 3)
        p95 = round(base * 1.15, 3)
        p99 = round(base * 1.25, 3)
        mx = round(base * 1.4, 3)
        sub50 = round(min(p50 * 0.5, 2.0 * jobs * layers), 3)
        sub95 = round(min(p95 * 0.7, sub50 * 1.25), 3)
        first95 = p95 if layers == 1 else round(max(sub95, p95 * 0.9), 3)
        tail95 = round(min(p95 * 0.35, 15.0 + 0.2 * jobs), 3)

    sum_ms = round(events * p50 / 1000.0, 4)
    sleep_ms = events * (pause_us / 1000.0) * (1.15 if pause_us else 0.0)
    wall_ms = round(sum_ms + sleep_ms + 0.1, 4)

    cpu_ms = round(min((threads + 0.5) * wall_ms, (0.2 if rows_each == 0 else (10.0 + 2.5 * rows_each * layers) * scale) + (3.0 if pause_us else 0.0)), 3)
    user_ms = round(cpu_ms * 0.25, 3)
    system_ms = round(cpu_ms - user_ms, 3)
    cpu_us_event = round(cpu_ms * 1000.0 / events, 3)
    caller_us_event = round(cpu_us_event * (0.0 if (rows_each == 0 and pause_us == 0) else 0.2), 3)
    nvcsw_total = 0 if rows_each == 0 else events * rows_each * layers
    nivcsw_total = 0 if rows_each < 96 else events * (threads // 16)

    return dict(
        threads=threads,
        layers=layers,
        rows_each=rows_each,
        pause_us=pause_us,
        jobs_each=jobs,
        notify=notify,
        rounds=6,
        events=events,
        p50_us=p50,
        p95_us=p95,
        p99_us=p99,
        max_us=mx,
        submit_p50_us=sub50,
        submit_p95_us=sub95,
        first_p95_us=first95,
        tail_p95_us=tail95,
        sum_ms=sum_ms,
        wall_ms=wall_ms,
        user_ms=user_ms,
        system_ms=system_ms,
        cpu_ms=cpu_ms,
        cpu_us_event=cpu_us_event,
        caller_us_event=caller_us_event,
        worker_nvcsw_event=round(nvcsw_total / events, 4),
        worker_nivcsw_event=round(nivcsw_total / events, 4),
    )


def fixture():
    # Build all 108 cases independently of the validator's schedule iterator.
    rows = []
    for threads in (16, 32, 64):
        for layers, sizes in ((1, (0, 1, 2, 4, 8, 16, 24, 32, 48, 96, 256)),
                              (2, (0, 1, 2, 4, 8, 16, 24))):
            for rows_each in sizes:
                for pause_us in (0, 300):
                    rows.append(make_row(threads, layers, rows_each, pause_us))
    return rows


class SmallBatchTests(unittest.TestCase):
    def test_matrix_schedule_and_duplicates(self):
        rows = fixture()
        self.assertEqual(len(rows), 108)
        res = audit.report(rows)
        self.assertEqual(res["cases"], 108)
        self.assertEqual(res["pools"], [16, 32, 64])
        self.assertEqual(res["rounds"], 6)
        self.assertEqual(res["events"], 384)
        self.assertEqual(len(res["rows"]), 108)

        # Verify chunking at rows_each=256 and notify transitions across pools.
        by_key = {(r["threads"], r["layers"], r["rows_each"], r["pause_us"]): r for r in res["rows"]}
        self.assertEqual((by_key[16, 1, 256, 0]["jobs_each"], by_key[16, 1, 256, 0]["notify"]), (64, "all"))
        self.assertEqual((by_key[32, 1, 256, 0]["jobs_each"], by_key[32, 1, 256, 0]["notify"]), (128, "all"))
        self.assertEqual((by_key[64, 1, 256, 0]["jobs_each"], by_key[64, 1, 256, 0]["notify"]), (256, "all"))
        self.assertEqual(by_key[16, 1, 16, 0]["notify"], "all")
        self.assertEqual(by_key[32, 1, 16, 0]["notify"], "one")
        self.assertEqual(by_key[64, 1, 48, 0]["notify"], "one")
        self.assertEqual(by_key[64, 1, 96, 0]["notify"], "all")
        self.assertEqual(by_key[64, 2, 0, 0]["notify"], "none")

        # Out-of-order matrix rows must fail.
        for i, j in ((0, 1), (21, 22), (35, 36), (71, 72), (106, 107)):
            shuffled = rows.copy()
            shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
            with self.subTest(swap=(i, j)), self.assertRaises(ValueError):
                audit.report(shuffled)

        # Missing, extra, or duplicated rows must fail.
        for label, bad in (
            ("short", rows[:107]),
            ("extra", rows + rows[:1]),
            ("duplicate_len_108", rows[:1] + rows[:107]),
        ):
            with self.subTest(case=label), self.assertRaises(ValueError):
                audit.report(bad)

    def test_comparisons_and_band_summary(self):
        rows = fixture()
        # Zero CPU edge case for ratio=None coverage.
        rows[0].update(user_ms=0.0, system_ms=0.0, cpu_ms=0.0, cpu_us_event=0.0, caller_us_event=0.0)
        res = audit.report(rows)
        by_key = {(r["threads"], r["layers"], r["rows_each"], r["pause_us"]): r for r in res["rows"]}

        self.assertIsNone(by_key[64, 1, 0, 0]["vs16"]["cpu_us_event"]["ratio"])
        self.assertEqual(by_key[16, 1, 16, 0]["vs16"]["p50_us"], dict(delta=0.0, ratio=1.0))
        self.assertEqual(by_key[32, 1, 16, 0]["vs32"]["p95_us"], dict(delta=0.0, ratio=1.0))

        e64 = by_key[64, 1, 256, 300]
        e16 = by_key[16, 1, 256, 300]
        self.assertAlmostEqual(e64["worker_us_event"], e64["cpu_us_event"] - e64["caller_us_event"], places=3)
        self.assertAlmostEqual(e64["vs16"]["p99_us"]["delta"], e64["p99_us"] - e16["p99_us"], places=3)
        self.assertAlmostEqual(e64["vs16"]["p99_us"]["ratio"], e64["p99_us"] / e16["p99_us"], places=4)

        bands = {(b["layers"], b["band"]): b for b in res["summary_64_vs16"]}
        self.assertEqual(len(bands), 7)
        self.assertEqual(bands[1, "large_96_256"]["cases"], 4)
        self.assertEqual(bands[1, "large_96_256"]["deltas"]["p99_us"]["worst_case"]["rows_each"], 256)
        self.assertEqual(bands[2, "mid_16_24"]["cases"], 4)

    def test_bad_values_quantiles_and_cpu(self):
        base = fixture()
        # Index 2 is (threads=16, layers=1, rows_each=1, pause_us=0).
        r1 = base[2]
        # Index 3 is (threads=16, layers=1, rows_each=1, pause_us=300).
        r1_pause = base[3]
        # Index 24 is (threads=16, layers=2, rows_each=1, pause_us=0).
        r2 = base[24]
        # Index 20 is (threads=16, layers=1, rows_each=256, pause_us=0).
        r256 = base[20]

        mutations = [
            (2, dict(threads=32), "wrong_threads"),
            (2, dict(threads=True), "bool_threads"),
            (2, dict(rounds=5), "wrong_rounds"),
            (2, dict(events=36), "wrong_events"),
            (2, dict(jobs_each=2), "wrong_jobs_each"),
            (20, dict(jobs_each=256), "wrong_chunked_jobs"),
            (2, dict(notify="all"), "wrong_notify"),
            (0, dict(notify="one"), "empty_notify"),
            (2, dict(p50_us=0.0), "zero_p50"),
            (2, dict(p50_us=float("nan")), "nan_p50"),
            (2, dict(p95_us=float("inf")), "inf_p95"),
            (2, dict(p99_us=float("-inf")), "ninf_p99"),
            (2, dict(cpu_ms=float("nan")), "nan_cpu_ms"),
            (2, dict(p50_us=False), "bool_p50"),
            (2, dict(p50_us=-1.0), "neg_p50"),
            (2, dict(p50_us=r1["p95_us"] + 1.0), "p50_gt_p95"),
            (2, dict(p95_us=r1["p99_us"] + 1.0, first_p95_us=r1["p99_us"] + 1.0), "p95_gt_p99"),
            (2, dict(p99_us=r1["max_us"] + 1.0), "p99_gt_max"),
            (2, dict(submit_p50_us=0.0), "zero_submit_p50"),
            (2, dict(submit_p50_us=r1["submit_p95_us"] + 0.5), "sub50_gt_sub95"),
            (2, dict(submit_p50_us=r1["p50_us"] + 0.1, submit_p95_us=r1["p50_us"] + 0.2), "sub50_gt_p50"),
            (2, dict(submit_p95_us=r1["first_p95_us"] + 0.1), "sub95_gt_first95"),
            (2, dict(first_p95_us=r1["p95_us"] - 0.1), "single_layer_first95"),
            (24, dict(first_p95_us=r2["p95_us"] + 0.1), "two_layer_first95_gt_p95"),
            (2, dict(tail_p95_us=r1["p95_us"] + 0.1), "tail_gt_p95"),
            (2, dict(sum_ms=0.0), "zero_sum_ms"),
            (2, dict(wall_ms=r1["sum_ms"] - 0.01), "wall_lt_sum"),
            (3, dict(wall_ms=r1_pause["sum_ms"] + 50.0), "paused_wall_below_sleep"),
            (2, dict(sum_ms=round(384 * r1["max_us"] / 1000.0 + 1.0, 4),
                     wall_ms=round(384 * r1["max_us"] / 1000.0 + 2.0, 4)), "sum_gt_max_bound"),
            (2, dict(sum_ms=round(192 * r1["p50_us"] / 1000.0 - 1.0, 4)), "sum_lt_p50_bound"),
            (2, dict(user_ms=r1["user_ms"] + 0.01), "cpu_sum_mismatch"),
            (2, dict(cpu_us_event=r1["cpu_us_event"] + 0.01), "cpu_per_event_mismatch"),
            (2, dict(caller_us_event=r1["cpu_us_event"] + 0.01), "caller_gt_cpu"),
            (2, dict(user_ms=100.0, system_ms=200.0, cpu_ms=300.0,
                     cpu_us_event=round(300000.0 / 384, 3)), "cpu_gt_pool_capacity"),
            (2, dict(worker_nvcsw_event=1.001), "nvcsw_non_integer_ratio"),
            (20, dict(worker_nivcsw_event=0.001), "nivcsw_non_integer_ratio"),
            (2, dict(extra=1), "extra_key"),
        ]
        for idx, patch_fields, label in mutations:
            rows = fixture()
            rows[idx].update(patch_fields)
            with self.subTest(case=label), self.assertRaises(ValueError):
                audit.report(rows)

        # Missing required key and non-dict element.
        rows = fixture()
        del rows[-1]["cpu_ms"]
        with self.assertRaises(ValueError):
            audit.report(rows)
        rows = fixture()
        rows[0] = []
        with self.assertRaises(ValueError):
            audit.report(rows)
        self.assertEqual(r256["jobs_each"], 64)

    def test_bad_jsonl_files(self):
        valid_line = json.dumps(fixture()[0]) + "\n"
        dup_line = valid_line.replace('{"threads":', '{"threads":16,"threads":', 1)
        nan_line = valid_line.replace('"p50_us": 0.2', '"p50_us": NaN')
        inf_line = valid_line.replace('"p50_us": 0.2', '"p50_us": Infinity')
        ninf_line = valid_line.replace('"p50_us": 0.2', '"p50_us": -Infinity')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.jsonl"
            for label, content in (
                ("empty", ""),
                ("no_newline", valid_line[:-1]),
                ("truncated", "{}\n{"),
                ("not_dict", "[1]\n"),
                ("dup_key", dup_line),
                ("nan", nan_line),
                ("inf", inf_line),
                ("neg_inf", ninf_line),
            ):
                p.write_text(content, encoding="utf-8")
                with self.subTest(case=label), self.assertRaises(ValueError):
                    audit.read(p)

    def test_cli_root_table_and_errors(self):
        rows = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump_jsonl(root / audit.DEFAULT_NAME, rows)
            alt = root / "alt.jsonl"
            dump_jsonl(alt, rows)

            # --root default JSON output
            with redirect_stdout(StringIO()) as out:
                audit.main(["--root", str(root)])
            parsed = json.loads(out.getvalue())
            self.assertEqual(parsed["cases"], 108)
            self.assertEqual(len(parsed["rows"]), 108)

            # --root --table output
            with redirect_stdout(StringIO()) as out:
                audit.main(["--root", str(root), "--table"])
            txt = out.getvalue()
            for header in ("layers=1, pause_us=0", "layers=1, pause_us=300",
                           "layers=2, pause_us=0", "layers=2, pause_us=300",
                           "64-thread risk summary"):
                self.assertIn(header, txt)

            # --root with relative filename and direct positional path without --root
            for argv in (["--root", str(root), "alt.jsonl"], [str(alt)]):
                with redirect_stdout(StringIO()) as out:
                    audit.main(argv)
                self.assertEqual(json.loads(out.getvalue())["cases"], 108)

            # Default resolution uses HERE / DEFAULT_NAME
            self.assertEqual(audit.resolve_path(None, None), audit.HERE / audit.DEFAULT_NAME)

            # Errors must exit with code 2 and must not leak private text.
            raw = (root / audit.DEFAULT_NAME).read_text(encoding="utf-8")
            bad_cases = (
                raw[:-1],
                raw.replace('{"threads":', '{"threads":"private","threads":', 1),
                raw.replace('"p50_us": 0.2', '"p50_us": NaN', 1),
                '{"private": 1}\n',
                "private\n",
            )
            for payload in bad_cases:
                bad_file = root / "bad.jsonl"
                bad_file.write_text(payload, encoding="utf-8")
                with redirect_stderr(StringIO()) as err, redirect_stdout(StringIO()) as out, \
                        self.assertRaises(SystemExit) as ex:
                    audit.main(["--root", str(root), "bad.jsonl"])
                self.assertEqual(ex.exception.code, 2)
                self.assertEqual(out.getvalue(), "")
                self.assertNotIn("private", err.getvalue())

            # Unreadable / missing file
            with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as ex:
                audit.main(["--root", str(root), "missing.jsonl"])
            self.assertEqual(ex.exception.code, 2)
            self.assertIn("unreadable input", err.getvalue())

            # Mocked default path with no arguments
            with patch.object(Path, "read_text", return_value=raw), redirect_stdout(StringIO()) as out:
                audit.main([])
            self.assertEqual(json.loads(out.getvalue())["cases"], 108)


if __name__ == "__main__":
    unittest.main()
