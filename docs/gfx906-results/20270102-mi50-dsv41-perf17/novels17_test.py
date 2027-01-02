"""Offline checks for novels17.py. All novel workloads here are synthetic."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import novels17 as audit
from mi50_engram_long17 import document


def worker(t, calls, workers=16):
    return [t, workers, calls, calls*144, calls*4096, 0, calls*8192, 0]


def probe(prefix, size=131072, workers=16):
    # Simulate a split leading word and a separate colon token with padding.
    def count(s):
        return 8 + len(s.split()) + int(s.startswith(("South ", "River "))) + int("Marks: x" in s)
    prompt, code, info = document(count, size, 41, prefix)
    common = dict(cache_n=0, step=0, correct=True, finish="stop", sha256=audit.digest(code),
                  input_hash=audit.digest(json.dumps([dict(role="user", content=prompt)])))
    a = dict(case="long", valid=True, prompt_n=size, seed=41, prefix_set=prefix, completion_tokens=3,
             ttft=300.5, seconds=301.0, prefill_tps=size/300, prompt_ms=300000.0, **info, **common)
    c = dict(before=worker(10000, 150, workers), after=worker(10302, 250, workers),
             before_ms=11000, after_ms=312500, **common)
    t = dict(size=size, peak=[73, 85, 78], nvme_peak_mc=58000, pauses=[], seconds=305, nvme_read_mib=2)
    return a, c, t


def write_novel(root, tag, size, a, c, therm, requests=None):
    stem = f"{tag}novel-{size}"
    (root / (stem + ".jsonl")).write_text(json.dumps(a) + "\n", encoding="utf-8")
    (root / (stem + "-egcounts.jsonl")).write_text(json.dumps(c) + "\n", encoding="utf-8")
    (root / (stem + "-thermal.json")).write_text(json.dumps(therm), encoding="utf-8")
    if requests is not None:
        (root / (stem + "-requests.json")).write_text(json.dumps(requests), encoding="utf-8")


def repeat_probe(prefix, size=131072, workers=16):
    a, c, therm = probe(prefix, size, workers)
    c["before"] = worker(11000, 300, workers)
    c["after"] = worker(11302, 310, workers)
    c["before_ms"] = 400000
    c["after_ms"] = 701500
    return a, c, therm


def sample_profiles():
    return {
        "p17j": {"changes_from_perf16e": {"DS4_ENGRAM_CACHE_MB": "2048"}},
        "p17k": {"changes_from_perf16e": {"DS4_ENGRAM_CACHE_MB": "2048"}},
        "p17ka": {"changes_from_perf16e": {"DS4_ENGRAM_CACHE_MB": "2048", "DS4_PLACE_HASH": "1"}},
        "p17kb": {"changes_from_perf16e": {"DS4_ENGRAM_CACHE_MB": "2048", "DS4_ENGRAM_THREADS": "64"}},
        "p17kc": {"changes_from_perf16e": {"DS4_ENGRAM_CACHE_MB": "2048"}},
        "p17kd": {"changes_from_perf16e": {"DS4_ENGRAM_CACHE_MB": "2048", "DS4_ENGRAM_THREADS": "16"}},
    }


def record(ms, reads, ram, dup, cached=500):
    return (f"ds4 egcache17 t_ms={ms} rows={reads+ram+dup} hits={ram+dup} dup={dup} reads={reads} "
            f"cached={cached} cap=2000 wait_us={ms} io_us={ms*2} bad=0\n")


def parse_log(*lines):
    with patch.object(Path, "exists", return_value=True), patch.object(Path, "open", return_value=StringIO("".join(lines))):
        return audit.counters(Path("synthetic.log"))


class NovelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.j, cls.k = probe(0), probe(1)

    def test_header_body_and_miss(self):
        j, k = [audit.validate(a, c, 131072) for a, c, _ in (self.j, self.k)]
        self.assertEqual(j["body_hash"], k["body_hash"])
        self.assertNotEqual(j["input_hash"], k["input_hash"])
        self.assertNotEqual(j["header_padding"], k["header_padding"])
        self.assertEqual(j["io"]["worker_reads"], 100)
        self.assertEqual(j["io"]["worker_4k_equivalents_per_read"], 1)
        self.assertEqual(j["io"]["worker_read_amplification"], 4096/144)
        a, c, _ = deepcopy(self.j)
        for obj in (a, c):
            obj.update(correct=False, sha256=audit.digest("synthetic miss"))
        self.assertFalse(audit.validate(a, c, 131072)["correct"])
        a["correct"] = True
        with self.assertRaises(audit.AuditError):
            audit.validate(a, c, 131072)

    def test_broken_client_pair(self):
        for side, field, value in [(0, "body_hash", "a"*64), (0, "prefix_set", 3),
                                   (0, "valid", False), (0, "cache_n", True), (1, "cache_n", 1),
                                   (0, "step", 1), (0, "prompt_n", 262040), (0, "completion_tokens", 17),
                                   (1, "input_hash", "b"*64), (1, "sha256", "d"*64),
                                   (0, "prefill_tps", 437), (1, "after_ms", 11001),
                                   (1, "before", worker(10000, 300))]:
            pair = deepcopy(self.j)
            pair[side][field] = value
            with self.subTest(field=field), self.assertRaises(audit.AuditError):
                audit.validate(*pair[:2], 131072)
        a, c, _ = deepcopy(self.j)
        a["input_hash"] = c["input_hash"] = "0"*64
        with self.assertRaises(audit.AuditError):
            audit.validate(a, c, 131072)

    def test_sensor_validation(self):
        for field, value in [("size", 262040), ("peak", [65, 99, 77]), ("peak", [74, 80]),
                             ("nvme_peak_mc", 58.2), ("nvme_read_mib", -1),
                             ("pauses", [float("nan")]), ("seconds", 295)]:
            with self.subTest(field=field), self.assertRaises(audit.AuditError):
                audit.thermal(dict(self.j[2], **{field: value}), 131072, 302)

    def test_sample_bounds_and_ram(self):
        log = parse_log(record(11000, 150, 100, 2), record(20000, 155, 110, 4),
                        record(30000, 215, 145, 9), record(312500, 250, 160, 10))
        for clock in (None, [11000, 312500]):
            sample = audit.interior(log, 150, 250, clock)
            self.assertEqual(sample["samples"], 2)
            self.assertEqual((sample["ram_hits"], sample["duplicates"], sample["reads"]), (35, 5, 60))
            self.assertEqual(sample["read_coverage_pct"], 60)
            self.assertEqual(sample["rows"], 100)
        with self.assertRaises(audit.AuditError):
            audit.interior(log, 150, 250, [35000, 36000])
        plateau = parse_log(record(11, 150, 100, 5), record(20, 150, 190, 5))
        self.assertNotIn("rows", audit.interior(plateau, 150, 150))
        exact = audit.interior(plateau, 150, 150, [10, 21])
        self.assertEqual(exact["ram_hit_pct"], 100)
        self.assertIsNone(exact["read_coverage_pct"])

    def test_monitor_scope(self):
        samples = [worker(t, t) for t in (10, 15, 20, 25, 30)]
        reply = dict(windows=[dict(window="p17j-131072", rc=0, first=15, last=25,
                                   io=audit.delta(samples[1], samples[3], True))])
        log = parse_log(record(1, 15, 10, 2), record(2, 16, 11, 3),
                        record(3, 24, 21, 4), record(4, 25, 22, 4))
        with patch.object(audit, "monitor", return_value=reply), patch.object(audit, "read", return_value=samples), \
                patch.object(Path, "exists", return_value=True), patch.object(audit, "counters", return_value=log):
            out = audit.ordinary_windows(Path("."), "p17j", "2027-01-02T00:00:00+03:00")[131072]
            self.assertEqual(out["engine"]["reads"], 8)
            self.assertEqual(out["engine"]["samples"], 2)
            self.assertIsNone(out["io"]["worker_write_bytes"])
            reply["windows"] *= 2
            with self.assertRaises(audit.AuditError):
                audit.ordinary_windows(Path("."), "p17j", "2027-01-02T00:00:00+03:00")

    def test_bad_engine(self):
        good = record(200, 101, 600, 21)
        for bad in [record(210, 100, 610, 22), record(100, 103, 604, 22),
                    good.replace("bad=0", "bad=1"), good.replace("rows=722", "rows=700"),
                    good.replace("cap=2000", "cap=300"), good[:-6]]:
            with self.subTest(bad=bad), self.assertRaises(audit.AuditError):
                parse_log(good, bad)

    def test_real_controls_and_rounding(self):
        groups = audit.report(audit.HERE, ["p17j"], controls_only=True)
        for item, ms in zip(groups, (269443.6, 535010.7)):
            r = item["ordinary"]
            self.assertEqual(r["prefill_tps"], 1000*item["tokens"]/ms)
        real = audit.one(audit.HERE / "p17j-131072.jsonl")
        real["rows"][0]["timings"]["prompt_per_second"] += .1
        with patch.object(audit, "one", return_value=real), self.assertRaises(audit.AuditError):
            audit.notebook(audit.HERE, "p17j", 131072)

    def test_cli_with_engine_and_both_sizes(self):
        import sys
        inputs = {}
        for size in audit.SIZES:
            for prefix, tag in enumerate(["p17j", "p17k"]):
                a, c, therm = probe(prefix, size)
                offset = 500000 if size == 262040 else 0
                bump = 400 if offset else 0
                c["before_ms"] += offset
                c["after_ms"] += offset
                for key in ("before", "after"):
                    c[key] = worker(c[key][0] + offset/1000, c[key][2] + bump)
                for ext, row in [(".jsonl", a), ("-egcounts.jsonl", c), ("-thermal.json", therm)]:
                    inputs[f"{tag}novel-{size}{ext}"] = json.dumps(row) + "\n"
        log = "".join([record(20000, 160, 20, 5), record(30000, 240, 100, 10),
                       record(520000, 560, 120, 15), record(530000, 620, 190, 20)])
        inputs["p17k-novel-counters.log"] = log
        real_open = Path.open

        def open_file(path, *args, **kwargs):
            if path.name in inputs:
                return StringIO(inputs[path.name])
            return real_open(path, *args, **kwargs)

        with patch.object(Path, "open", open_file), patch.object(Path, "exists", lambda p: p.name in inputs), \
                patch.object(sys, "argv", ["novels17.py", "--json", "p17j", "p17k"]), redirect_stdout(StringIO()) as buf:
            audit.main()
        rows = json.loads(buf.getvalue())
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[2]["novel"]["engine"]["read_coverage_pct"], 80)
        self.assertEqual(rows[3]["novel"]["engine"]["read_coverage_pct"], 60)
        self.assertTrue(all(r["novel"]["correct"] for r in rows))
        with redirect_stdout(StringIO()) as buf:
            audit.display(rows)
        self.assertIn("80.00%", buf.getvalue())

    def test_revisit_scope(self):
        groups = audit.report(audit.HERE, ["p17j", "p17jr"])
        for g in groups[2:]:
            self.assertEqual(g["novel"]["traffic"]["prompt_tokens"], g["tokens"])
            self.assertTrue(g["novel"]["correct"])
            self.assertIn("vs_first", g)
        read = audit.read
        for n in (0, True, 2):
            def wrong(path):
                if path.name.endswith("-requests.json"):
                    return {"requests": n, "prompt_tokens": 131072}
                return read(path)
            with patch.object(audit, "read", side_effect=wrong), self.assertRaises(audit.AuditError):
                audit.report(audit.HERE, ["p17j", "p17jr"], [131072])

    def test_timing_and_reference_selection(self):
        baseline = audit.notebook(audit.HERE, "p17j", 131072)
        table = {}
        for tag, (a, c, t) in zip(("p17j", "p17k"), (self.j, self.k)):
            stem = tag + "novel-131072"
            table[stem+".jsonl"] = [a]
            table[stem+"-egcounts.jsonl"] = [c]
            table[stem+"-thermal.json"] = t
        with patch.object(audit, "read", side_effect=lambda p: table[p.name]), \
                patch.object(audit, "notebook", return_value=baseline), patch.object(Path, "exists", return_value=False):
            groups = audit.report(audit.HERE, ["p17j", "p17k"], [131072])
            self.assertNotIn("vs_own_ordinary", groups[1])
            self.assertEqual(groups[1]["vs_novel_j"]["prefill_change_pct"], 0)
            self.assertAlmostEqual(groups[0]["vs_ordinary_j"]["prefill_change_pct"],
                                   (269443.6/300000-1)*100)
            self.assertIsNone(groups[0]["novel"]["engine"])
            for ext in (".jsonl", "-egcounts.jsonl"):
                table["p17knovel-131072"+ext] = table["p17jnovel-131072"+ext]
            with self.assertRaises(audit.AuditError):
                audit.report(audit.HERE, ["p17j", "p17k"], [131072])

    def test_64_worker_profiles_repeats_and_monitors(self):
        origin = "2027-01-02T00:00:00+03:00"
        from datetime import datetime
        base_t = datetime.fromisoformat(origin).timestamp()
        baseline = audit.notebook(audit.HERE, "p17j", 131072)
        kb_ordinary = deepcopy(baseline)
        kb_ordinary["thermal"]["harness_s"] = 20.0
        j_ordinary = deepcopy(baseline)
        j_ordinary["thermal"]["harness_s"] = 20.0

        def fake_notebook(_root, tag, _n):
            return deepcopy(kb_ordinary if tag == "p17kb" else j_ordinary)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "profiles.json").write_text(json.dumps(sample_profiles()), encoding="utf-8")
            write_novel(root, "p17j", 131072, *probe(0, 131072, 16))
            write_novel(root, "p17ka", 131072, *probe(1, 131072, 16))
            write_novel(root, "p17kar", 131072, *repeat_probe(8, 131072, 16),
                        requests={"requests": 1, "prompt_tokens": 131072})
            write_novel(root, "p17kb", 131072, *probe(2, 131072, 64))
            write_novel(root, "p17kbr", 131072, *repeat_probe(7, 131072, 64),
                        requests={"requests": 1, "prompt_tokens": 131072})
            write_novel(root, "p17kc", 131072, *probe(3, 131072, 16))
            write_novel(root, "p17kd", 131072, *probe(4, 131072, 16))
            (root / "p17kb-131072-thermal.json").write_text("{}", encoding="utf-8")
            events = {
                "p17jlive": {"rc": 0, "events": [["00:00:10", "begin p17j-131072"], ["00:00:30", "timing p17j-131072"]]},
                "p17kblive": {"rc": 0, "events": [["00:00:10", "begin p17kb-131072"], ["00:00:30", "timing p17kb-131072"]]},
            }
            (root / "power-events.json").write_text(json.dumps(events), encoding="utf-8")
            (root / "p17j-egio.jsonl").write_text(
                "".join(json.dumps(worker(base_t + n, n, 16)) + "\n" for n in (10, 15, 20, 25, 30)),
                encoding="utf-8")
            (root / "p17kb-egio.jsonl").write_text(
                "".join(json.dumps(worker(base_t + n, n, 64)) + "\n" for n in (10, 15, 20, 25, 30)),
                encoding="utf-8")

            with patch.object(audit, "notebook", side_effect=fake_notebook):
                groups = audit.report(root, ["p17j", "p17ka", "p17kar", "p17kb", "p17kbr", "p17kc", "p17kd"],
                                      [131072], midnight=origin)
            by_tag = {g["tag"]: g for g in groups}
            self.assertEqual(by_tag["p17j"]["novel"]["engram_workers"], 16)
            self.assertEqual(by_tag["p17j"]["ordinary"]["monitor"]["engram_workers"], 16)
            self.assertEqual(by_tag["p17ka"]["novel"]["engram_workers"], 16)
            self.assertEqual(by_tag["p17kar"]["novel"]["engram_workers"], 16)
            self.assertIn("vs_first", by_tag["p17kar"])
            self.assertEqual(by_tag["p17kb"]["novel"]["engram_workers"], 64)
            self.assertEqual(by_tag["p17kb"]["ordinary"]["monitor"]["engram_workers"], 64)
            self.assertIn("vs_novel_j", by_tag["p17kb"])
            self.assertEqual(by_tag["p17kbr"]["novel"]["engram_workers"], 64)
            self.assertIn("vs_first", by_tag["p17kbr"])
            self.assertEqual(by_tag["p17kc"]["novel"]["engram_workers"], 16)
            self.assertEqual(by_tag["p17kd"]["novel"]["engram_workers"], 16)

            # Monitor mismatch on 64-worker tag or 16-worker J must fail (via report and direct ordinary_windows).
            (root / "p17kb-egio.jsonl").write_text(
                "".join(json.dumps(worker(base_t + n, n, 16)) + "\n" for n in (10, 15, 20, 25, 30)),
                encoding="utf-8")
            with self.assertRaises(audit.AuditError):
                audit.ordinary_windows(root, "p17kb", origin)
            with patch.object(audit, "notebook", side_effect=fake_notebook), self.assertRaises(audit.AuditError):
                audit.report(root, ["p17j", "p17kb"], [131072], midnight=origin)
            (root / "p17kb-egio.jsonl").write_text(
                "".join(json.dumps(worker(base_t + n, n, 64)) + "\n" for n in (10, 15, 20, 25, 30)),
                encoding="utf-8")
            (root / "p17j-egio.jsonl").write_text(
                "".join(json.dumps(worker(base_t + n, n, 64)) + "\n" for n in (10, 15, 20, 25, 30)),
                encoding="utf-8")
            with patch.object(audit, "notebook", side_effect=fake_notebook), self.assertRaises(audit.AuditError):
                audit.report(root, ["p17j", "p17kb"], [131072], midnight=origin)

    def test_width_mismatches_bad_aliases_and_corrupt_profiles(self):
        a64, c64, _ = probe(1, 131072, 64)
        self.assertEqual(audit.validate(a64, c64, 131072, workers=64)["engram_workers"], 64)
        with self.assertRaises(audit.AuditError):
            audit.validate(a64, c64, 131072)
        with self.assertRaises(audit.AuditError):
            audit.validate(*self.j[:2], 131072, workers=64)

        baseline = audit.notebook(audit.HERE, "p17j", 131072)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "profiles.json").write_text(json.dumps(sample_profiles()), encoding="utf-8")
            write_novel(root, "p17j", 131072, *probe(0, 131072, 16))
            write_novel(root, "p17ka", 131072, *probe(1, 131072, 16))
            write_novel(root, "p17kar", 131072, *repeat_probe(8, 131072, 16),
                        requests={"requests": 1, "prompt_tokens": 131072})
            write_novel(root, "p17kb", 131072, *probe(2, 131072, 64))
            write_novel(root, "p17kbr", 131072, *repeat_probe(7, 131072, 64),
                        requests={"requests": 1, "prompt_tokens": 131072})

            with patch.object(audit, "notebook", return_value=baseline):
                # Orphan or reordered repeats must fail.
                for bad_tags in (["p17j", "p17kar"], ["p17j", "p17kbr"], ["p17j", "p17kar", "p17ka"],
                                 ["p17j", "p17r"], ["p17j", "p17jrr"], ["p17j", "p17ka", "p17karr"],
                                 ["p17j", "p17kax"], ["p17j", "p17l"], ["p17j", "p17lr"]):
                    with self.subTest(bad_tags=bad_tags), self.assertRaises(audit.AuditError):
                        audit.report(root, bad_tags, [131072])

                # Wrong worker width on 64-declared base or repeat, or 64 on 16-declared base/repeat.
                write_novel(root, "p17kbr", 131072, *repeat_probe(7, 131072, 16),
                            requests={"requests": 1, "prompt_tokens": 131072})
                with self.assertRaises(audit.AuditError):
                    audit.report(root, ["p17j", "p17kb", "p17kbr"], [131072])

                write_novel(root, "p17kb", 131072, *probe(2, 131072, 16))
                with self.assertRaises(audit.AuditError):
                    audit.report(root, ["p17j", "p17kb"], [131072])

                write_novel(root, "p17kar", 131072, *repeat_probe(8, 131072, 64),
                            requests={"requests": 1, "prompt_tokens": 131072})
                with self.assertRaises(audit.AuditError):
                    audit.report(root, ["p17j", "p17ka", "p17kar"], [131072])

                write_novel(root, "p17kc", 131072, *probe(3, 131072, 64))
                with self.assertRaises(audit.AuditError):
                    audit.report(root, ["p17j", "p17kc"], [131072])

                # Repeat traffic and prefix-sum rules stay enforced for 3-letter repeats like p17kar.
                write_novel(root, "p17kar", 131072, *repeat_probe(7, 131072, 16),
                            requests={"requests": 1, "prompt_tokens": 131072})
                with self.assertRaises(audit.AuditError):
                    audit.report(root, ["p17j", "p17ka", "p17kar"], [131072])
                write_novel(root, "p17kar", 131072, *repeat_probe(8, 131072, 16),
                            requests={"requests": 2, "prompt_tokens": 131072})
                with self.assertRaises(audit.AuditError):
                    audit.report(root, ["p17j", "p17ka", "p17kar"], [131072])

                # Corrupt profiles.json fails cleanly with AuditError.
                bad_profiles = sample_profiles()
                bad_profiles["p17kb"]["changes_from_perf16e"]["DS4_ENGRAM_THREADS"] = "32"
                (root / "profiles.json").write_text(json.dumps(bad_profiles), encoding="utf-8")
                with self.assertRaises(audit.AuditError):
                    audit.report(root, ["p17j", "p17kb"], [131072])
                (root / "profiles.json").write_text("{corrupt", encoding="utf-8")
                with self.assertRaises(audit.AuditError):
                    audit.report(root, ["p17j"], [131072])


if __name__ == "__main__":
    unittest.main()
