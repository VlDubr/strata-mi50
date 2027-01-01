"""Synthetic checks for the MI50 wear17 A/B report and its fail-closed input checks."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import statistics
import tempfile
import unittest

if __package__:
    from . import mi50_wear17_compare as c
else:
    import mi50_wear17_compare as c


TARGETS = (1152, 1280, 1408)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def make_row(pid, start, cached, *, ttft_scale=1.0, seconds_scale=1.0):
    prompt = TARGETS[pid % 3]
    ttft = (0.4 + 0.05 * (pid % 8)) * ttft_scale
    seconds = (2.0 + 0.1 * (pid % 4)) * seconds_scale
    return {
        "id": pid, "start": start, "end": start + seconds, "ttft": ttft, "seconds": seconds,
        "decode": 7.0 / seconds, "finish": "length", "cache_n": cached,
        "usage": {"prompt_tokens": prompt, "completion_tokens": 8,
                  "prompt_tokens_details": {"cached_tokens": cached}},
        "timings": {"cache_n": cached, "prompt_n": prompt - cached, "predicted_n": 8},
        "input_hash": digest(f"input-{pid}"), "sha256": digest(f"answer-{pid}"),
    }


def build_groups(cached_fn, *, ttft_scale=1.0, seconds_scale=1.0, reverse=False,
                 model="synthetic-model"):
    groups = []
    base = 100.0
    for p in range(3):
        for k in range(3):
            ids = list(range(k * 8, k * 8 + 8))
            start = base + p * 12.0 + k * 3.0
            rows = [make_row(pid, start, cached_fn(p, pid),
                             ttft_scale=ttft_scale, seconds_scale=seconds_scale) for pid in ids]
            if reverse:
                rows.reverse()
            wall = max(row["end"] for row in rows) - min(row["start"] for row in rows)
            total = sum(row["usage"]["completion_tokens"] for row in rows)
            groups.append({
                "model": model, "pass_index": p, "group": k, "ids": ids, "n": len(rows),
                "wall": wall, "total": total, "aggregate": total / wall,
                "median_decode": statistics.median(row["decode"] for row in rows),
                "ttft_max": max(row["ttft"] for row in rows), "rows": rows,
            })
    return groups


def a_cached(p, pid):
    return 0 if p == 0 else TARGETS[pid % 3] - 1


def b_cached(p, pid):
    if p == 0:
        return 0
    if p == 1:
        return max(0, TARGETS[pid % 3] - 1 - pid * 8)
    return 0 if pid < 8 else TARGETS[pid % 3] - 1


def build_io(first_ts, last_ts, *, wstep=1024, extra=None):
    samples = []
    idx = 0
    ts = round(first_ts, 3)
    while True:
        sample = {
            "ts": ts,
            "rbytes": 10_000_000 + idx * 4096,
            "wbytes": 1_000_000 + idx * wstep,
            "pgmajfault": idx // 5,
            "MemAvailable": 8_000_000_000 - idx * 1000,
            "SwapFree": 4_000_000_000 - idx * 10,
        }
        if extra:
            sample.update(extra)
        samples.append(sample)
        if ts >= last_ts:
            break
        idx += 1
        ts = round(first_ts + idx * 0.1, 3)
    return samples


def span(groups):
    rows = [row for group in groups for row in group["rows"]]
    return min(row["start"] for row in rows), max(row["end"] for row in rows)


def write_jsonl(path, items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = c.main([str(item) for item in argv])
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class WearCompareTest(unittest.TestCase):
    def write_case(self, tmp, a_groups, b_groups, a_io, b_io):
        paths = [Path(tmp) / name for name in ("A.jsonl", "A-io.jsonl", "B.jsonl", "B-io.jsonl")]
        write_jsonl(paths[0], a_groups)
        write_jsonl(paths[1], a_io)
        write_jsonl(paths[2], b_groups)
        write_jsonl(paths[3], b_io)
        return paths

    def test_valid_report_metrics_shuffled_rows_and_cache_variance(self):
        a_groups = build_groups(a_cached)
        b_groups = build_groups(b_cached, ttft_scale=0.8, seconds_scale=0.9, reverse=True)
        first = min(span(a_groups)[0], span(b_groups)[0]) - 0.5
        last = max(span(a_groups)[1], span(b_groups)[1]) + 0.5
        a_io = build_io(first, last, extra={"line": 1, "secret": "private-sentinel-a"})
        b_io = build_io(first, last, wstep=2048, extra={"secret": "private-sentinel-b"})
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.write_case(tmp, a_groups, b_groups, a_io, b_io)
            code, out, err = run_main(paths)
        self.assertEqual(code, 0, err)
        self.assertNotIn("private-sentinel", out)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertEqual(report["mismatches"], [])
        self.assertIn("not physical SSD writes", report["io_note"])

        for side, groups, samples, hits in (("A", a_groups, a_io, 48),
                                            ("B", b_groups, b_io, 40)):
            stats = report[side]
            self.assertEqual(stats["model"], "synthetic-model")
            self.assertEqual(len(stats["passes"]), 3)
            self.assertEqual(stats["total"]["counts"],
                             {"passes": 3, "groups": 9, "rows": 72, "io_samples": len(samples)})
            self.assertEqual(stats["total"]["cache_hits"], hits)
            rows = [row for group in groups for row in group["rows"]]
            self.assertAlmostEqual(stats["total"]["ttft_median"],
                                   statistics.median(row["ttft"] for row in rows))
            self.assertAlmostEqual(stats["total"]["ttft_max"], max(row["ttft"] for row in rows))
            self.assertAlmostEqual(stats["total"]["wall_total"], sum(group["wall"] for group in groups))
            self.assertAlmostEqual(stats["total"]["mem_available_min"],
                                   min(sample["MemAvailable"] for sample in samples))
            self.assertAlmostEqual(stats["total"]["swap_free_min"],
                                   min(sample["SwapFree"] for sample in samples))
            io = stats["total"]["sampled_io"]
            self.assertEqual((io["samples"], io["rbytes"], io["wbytes"], io["pgmajfault"]),
                             (len(samples), samples[-1]["rbytes"] - samples[0]["rbytes"],
                              samples[-1]["wbytes"] - samples[0]["wbytes"],
                              samples[-1]["pgmajfault"] - samples[0]["pgmajfault"]))
            self.assertLessEqual(io["max_gap"], c.MAX_SAMPLE_GAP)
            for p, pass_stats in enumerate(stats["passes"]):
                pass_rows = [row for group in groups if group["pass_index"] == p
                             for row in group["rows"]]
                start = min(row["start"] for row in pass_rows)
                end = max(row["end"] for row in pass_rows)
                window = [sample for sample in samples if start <= sample["ts"] <= end]
                self.assertEqual(pass_stats["pass"], p)
                self.assertEqual(pass_stats["counts"]["rows"], 24)
                self.assertEqual(pass_stats["counts"]["groups"], 3)
                self.assertEqual(pass_stats["counts"]["io_samples"], len(window))
                self.assertAlmostEqual(pass_stats["wall_total"],
                                       sum(group["wall"] for group in groups if group["pass_index"] == p))
                self.assertAlmostEqual(pass_stats["ttft_max"], max(row["ttft"] for row in pass_rows))
                self.assertAlmostEqual(pass_stats["mem_available_min"],
                                       min(sample["MemAvailable"] for sample in window))

        self.assertEqual([p["cache_hits"] for p in report["A"]["passes"]], [0, 24, 24])
        self.assertEqual([p["cache_hits"] for p in report["B"]["passes"]], [0, 24, 16])
        diffs = [abs(b_cached(p, pid) - a_cached(p, pid))
                 for p in range(3) for pid in range(24)
                 if a_cached(p, pid) != b_cached(p, pid)]
        self.assertEqual(report["cache_prefix_variance"]["differing_rows"], len(diffs))
        self.assertEqual(report["cache_prefix_variance"]["max_abs_delta"], max(diffs))
        self.assertEqual(report["A"]["passes"][0]["cache_prefix"], {"min": 0, "max": 0, "median": 0.0})
        self.assertEqual(report["B"]["passes"][1]["cache_prefix"]["max"],
                         max(b_cached(1, pid) for pid in range(24)))
        self.assertEqual(report["B"]["total"]["sampled_io"]["wbytes"],
                         2 * report["A"]["total"]["sampled_io"]["wbytes"])
        total = report["changes"]["total"]
        self.assertAlmostEqual(total["wbytes"]["change_pct"], 100.0)
        self.assertAlmostEqual(
            total["ttft_median"]["change_pct"],
            100.0 * (report["B"]["total"]["ttft_median"] / report["A"]["total"]["ttft_median"] - 1))
        self.assertEqual(total["wall_total"]["delta"],
                         report["B"]["total"]["wall_total"] - report["A"]["total"]["wall_total"])
        self.assertEqual(len(report["changes"]["passes"]), 3)

    def test_mismatches_are_reported_and_exit_nonzero(self):
        a_groups = build_groups(a_cached)
        b_groups = build_groups(b_cached, model="other-model")
        for group in b_groups:
            for row in group["rows"]:
                if row["id"] == 5:
                    row["input_hash"] = digest("other-input-5")
                if group["pass_index"] == 1 and row["id"] == 3:
                    row["sha256"] = digest("other-answer-3")
        first = min(span(a_groups)[0], span(b_groups)[0]) - 0.5
        last = max(span(a_groups)[1], span(b_groups)[1]) + 0.5
        io = build_io(first, last)
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.write_case(tmp, a_groups, b_groups, io, io)
            code, out, err = run_main(paths)
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        report = json.loads(out)
        self.assertFalse(report["ok"])
        fields = [(m["field"], m.get("pass"), m.get("id")) for m in report["mismatches"]]
        self.assertIn(("model", None, None), fields)
        for p in range(3):
            self.assertIn(("input_hash", p, 5), fields)
        self.assertIn(("sha256", 1, 3), fields)
        self.assertEqual(len(fields), 5)
        self.assertGreater(report["cache_prefix_variance"]["differing_rows"], 0)
        self.assertEqual(report["A"]["total"]["counts"]["rows"], 72)

    def test_bad_row_and_group_input_fails_closed(self):
        base_a = build_groups(a_cached)
        base_b = build_groups(a_cached)
        first = min(span(base_a)[0], span(base_b)[0]) - 0.5
        last = max(span(base_a)[1], span(base_b)[1]) + 0.5
        io = build_io(first, last)

        def mutate_row(change, pass_index=1):
            groups = build_groups(a_cached)
            change(next(row for group in groups for row in group["rows"]
                        if row["id"] == 7 and group["pass_index"] == pass_index))
            return groups

        def mutate_group(change):
            groups = build_groups(a_cached)
            change(groups[1])
            return groups

        def cold_row(row):
            prompt = row["usage"]["prompt_tokens"]
            row["cache_n"] = prompt - 1
            row["usage"]["prompt_tokens_details"]["cached_tokens"] = prompt - 1
            row["timings"]["cache_n"] = prompt - 1
            row["timings"]["prompt_n"] = 1

        def nan_row(row):
            row["ttft"] = float("nan")

        def changed_input_pass(row):
            row["input_hash"] = digest("changed-only-once")

        cases = (
            ("row shape", mutate_row(lambda row: row.pop("timings")), "invalid row shape"),
            ("finish", mutate_row(lambda row: row.update(finish="stop")), "incomplete generation"),
            ("short output", mutate_row(lambda row: row["usage"].update(completion_tokens=7)),
             "invalid completion length"),
            ("predicted", mutate_row(lambda row: row["timings"].update(predicted_n=7)),
             "incomplete generation"),
            ("prompt", mutate_row(lambda row: row["usage"].update(prompt_tokens=1000)),
             "invalid prompt length"),
            ("cache", mutate_row(lambda row: row.update(cache_n=0)),
             "invalid cache or token counts"),
            ("timing", mutate_row(lambda row: row.update(seconds=row["seconds"] + 0.2)),
             "invalid timing values"),
            ("negative ttft", mutate_row(lambda row: row.update(ttft=-0.1)),
             "invalid timing values"),
            ("digest", mutate_row(lambda row: row.update(input_hash="private-sentinel")),
             "invalid input_hash"),
            ("nan", mutate_row(nan_row), "invalid JSON"),
            ("cold", mutate_row(cold_row, pass_index=0), "first pass is not cold"),
            ("input drift", mutate_row(changed_input_pass), "input changed across passes"),
            ("wall", mutate_group(lambda group: group.update(wall=group["wall"] + 1)),
             "inconsistent wall"),
            ("total", mutate_group(lambda group: group.update(total=63)), "invalid total"),
            ("mixed model", mutate_group(lambda group: group.update(model="other")), "mixed models"),
            ("missing group", base_b[:-1], "expected 9 groups"),
            ("row id", mutate_row(lambda row: row.update(id=24)), "invalid row ID"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_jsonl(tmp / "A.jsonl", base_a)
            write_jsonl(tmp / "A-io.jsonl", io)
            write_jsonl(tmp / "B-io.jsonl", io)
            for name, groups, message in cases:
                with self.subTest(name=name):
                    write_jsonl(tmp / "B.jsonl", groups)
                    code, out, err = run_main([tmp / "A.jsonl", tmp / "A-io.jsonl",
                                               tmp / "B.jsonl", tmp / "B-io.jsonl"])
                    self.assertEqual(code, 2)
                    self.assertEqual(out, "")
                    self.assertIn(message, err)
                    self.assertNotIn("private-sentinel", err)
            code, out, err = run_main([tmp / "missing.jsonl", tmp / "A-io.jsonl",
                                       tmp / "B.jsonl", tmp / "B-io.jsonl"])
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("cannot read file", err)

    def test_bad_io_samples_fail_closed(self):
        a_groups = build_groups(a_cached)
        b_groups = build_groups(a_cached)
        first = min(span(a_groups)[0], span(b_groups)[0]) - 0.5
        last = max(span(a_groups)[1], span(b_groups)[1]) + 0.5
        io = build_io(first, last)
        first_start = span(a_groups)[0]
        last_end = span(a_groups)[1]

        cases = []
        missing = [dict(sample) for sample in io]
        missing[2].pop("wbytes")
        cases.append(("missing field", missing, "missing fields"))
        order = [dict(sample) for sample in io]
        order[4]["ts"] = order[3]["ts"]
        cases.append(("timestamp", order, "timestamps not increasing"))
        reset = [dict(sample) for sample in io]
        reset[5]["rbytes"] = reset[4]["rbytes"] - 1
        cases.append(("counter reset", reset, "rbytes decreased"))
        before = [sample for sample in io if sample["ts"] > first_start]
        cases.append(("no before", before, "no sample before"))
        after = [sample for sample in io if sample["ts"] < last_end]
        cases.append(("no after", after, "no sample after"))
        gap = [io[0], io[1], io[-1]]
        cases.append(("gap", gap, "sampling gap too large"))
        memory = [dict(sample) for sample in io]
        memory[3]["MemAvailable"] = -1
        cases.append(("memory", memory, "invalid MemAvailable"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_jsonl(tmp / "A.jsonl", a_groups)
            write_jsonl(tmp / "A-io.jsonl", io)
            write_jsonl(tmp / "B.jsonl", b_groups)
            for name, samples, message in cases:
                with self.subTest(name=name):
                    write_jsonl(tmp / "B-io.jsonl", samples)
                    code, out, err = run_main([tmp / "A.jsonl", tmp / "A-io.jsonl",
                                               tmp / "B.jsonl", tmp / "B-io.jsonl"])
                    self.assertEqual(code, 2)
                    self.assertEqual(out, "")
                    self.assertIn(message, err)


if __name__ == "__main__":
    unittest.main()
