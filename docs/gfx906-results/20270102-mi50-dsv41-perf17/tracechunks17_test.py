"""Synthetic traces derived in memory from the archived untraced I and J rows."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch
import unittest

import tracechunks17 as trace
from mi50_saturated17 import gaps


def fixture(tag="j72", edge=False):
    name = f"p17{tag}-{'edge105' if edge else 'tail'}.jsonl"
    data = trace.read(Path(trace.tail.__file__).parent / name)
    for j, w in enumerate(data[:-1] if edge else data):
        w["monotonic_start"] = 1000.0 + j*200
        pool = []
        for i, row in enumerate(w["rows"]):
            anchors = [(0, row["first"])]
            if i < 8:
                anchors.append((w["after"]-1, row.get("at_gate", w["trigger"])))
            anchors.append((row["chunks"]-1, row["last"]))
            stamps = [trace.us(row["first"])]
            for (p, a), (q, b) in zip(anchors, anchors[1:]):
                stamps.extend(trace.us(a+(b-a)*k/(q-p)) for k in range(1, q-p+1))
            stamps[-1] = trace.us(row["last"])
            row["chunks_us"] = stamps
            ds = [(b-a)/1e6 for a, b in zip(stamps, stamps[1:])]
            row["gaps"] = gaps(ds)
            # Retain exact span feasibility even after microsecond rounding.
            row["gaps"]["max"] = max(row["gaps"]["max"], (row["last"]-row["first"])/len(ds))
            if not edge:
                row["gaps"]["chunks"] = len(stamps)
                if i < 7:
                    pool.extend(ds)
        if not edge:
            w["long_gaps"] = gaps(pool)
    return data


class TestTrace(unittest.TestCase):
    def test_turn_series(self):
        for tag in ("i72", "j72", "i", "j"):
            with self.subTest(tag=tag):
                out = trace.report(fixture(tag))
                self.assertEqual(out["groups"]["later_passes"]["continuing_streams"], 14)
                self.assertEqual(out["groups"]["first_pass"]["waves"], 1)
                self.assertEqual(len(out["waves"]), 3)
                for wave in out["waves"]:
                    short = trace.brief(wave)
                    self.assertEqual(short["cache_n"][7], wave["streams"][7]["cache_n"])
                    self.assertEqual(short["case"], out["release"])
                for w in out["waves"]:
                    at72 = tag.endswith("72")
                    self.assertEqual(w["case"], 72 if at72 else 96)
                    self.assertEqual(w["phase"], "A_waiting" if at72 else "A_finished")
                    self.assertEqual(w["windows"]["R_end_to_A_first"]["signed_ms"] > 0, at72)
                    if not at72:
                        self.assertIsNone(w["windows"]["R_end_to_A_first"]["shared_ms"])
                    self.assertEqual(len(w["streams"]), 10)

    def test_full_edge(self):
        for tag in ("i", "j"):
            out = trace.report(fixture(tag, True), True)
            self.assertEqual(out["groups"]["all"]["continuing_streams"], 304)
            self.assertEqual(out["groups"]["later_passes"]["waves"], 19)
            self.assertEqual(out["groups"]["all"]["phases"], {"solo": 12, "pair": 26})
            self.assertIn("B_ttft", out["waves"][2]["windows"])
            self.assertEqual(set(out["waves"][0]["windows"]), {"A_ttft"})
            self.assertNotIn("R_end", out["waves"][2]["events_ms"])

    def test_validation(self):
        data = fixture()
        w = data[0]
        r = w["rows"][0]
        t = r["chunks_us"]
        for obj, key, value in (
            (w, "monotonic_start", float("inf")), (data[1], "monotonic_start", 1001),
            (w, "release_fragments_at_first", 13), (w, "trigger", w["trigger"]+0.000002),
            (w, "long_gaps", dict(w["long_gaps"], p50=0)),
            (r, "chunks_us", t[:-1]), (r, "chunks_us", [t[0]+1]+t[1:]),
            (r, "chunks_us", t[:5]+[t[4]-1]+t[6:]), (r, "chunks_us", t[:5]+[True]+t[6:]),
            (r, "gaps", dict(r["gaps"], p50=0)), (r, "sha256", "0"*64),
            (w, "reference_match", False), (r, "ttft", 0)):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                with self.assertRaises(ValueError):
                    trace.report(data)
                obj[key] = old
        with self.assertRaises(ValueError):
            trace.report(data[:-1])
        del r["chunks_us"]
        with self.assertRaises(ValueError):
            trace.report(data)

    def test_edge_validation(self):
        data = fixture("i", True)
        with self.assertRaises(ValueError):
            trace.report(data[:-1], True)
        data[-1]["complete"] = False
        with self.assertRaises(ValueError):
            trace.report(data, True)
        data[-1]["complete"] = True
        data[0]["rows"][1]["chunks_us"][11] -= 2
        with self.assertRaises(ValueError):
            trace.report(data, True)

    def test_tied_rounded_sends(self):
        w = fixture()[0]
        r = w["rows"][7]
        w["rows"][8]["start"] = r["chunks_us"][11]/1e6
        trace.check_trace(w, 7)
        w["release_fragments_at_first"] = 11
        trace.check_trace(w, 7)
        w["release_fragments_at_first"] = 10
        with self.assertRaises(ValueError):
            trace.check_trace(w, 7)

    def test_cli_and_atomic_failure(self):
        data = fixture()
        with patch.object(trace.sys, "argv", ["tracechunks17.py", "--summary", "a.jsonl"]), \
                patch.object(trace, "read", return_value=data), redirect_stdout(StringIO()) as out:
            trace.main()
        short = json.loads(out.getvalue())
        self.assertEqual(short["release"], 72)
        self.assertEqual(len(short["waves"]), 3)
        self.assertNotIn("streams", short["waves"][0])
        with patch.object(trace.sys, "argv", ["tracechunks17.py", "a.jsonl", "b.jsonl"]), \
                patch.object(trace, "read", side_effect=[data, data[:-1]]), \
                redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as ex:
                trace.main()
        self.assertEqual(ex.exception.code, 2)
        self.assertEqual(out.getvalue(), "")

    def test_scale_and_intersections(self):
        self.assertEqual(trace.scale([99999, 100000, 199999, 200000, 500000, 1000000]),
                         dict(ge_100_ms=5, ge_200_ms=3, ge_500_ms=2, ge_1000_ms=1))
        self.assertEqual(trace.common([(1, 5), (5, 6), (2, 6)], 2), [(2, 5), (5, 6)])
        self.assertEqual(trace.common([(1, 5), (5, 6)], 2), [])
        self.assertEqual(trace.common([(1, 9), (3, 5), (5, 6), (2, 6)], 3), [(3, 5), (5, 6)])

    def test_offsets_and_shared_gap(self):
        w = fixture()[0]
        start = trace.us(w["rows"][7]["end"])
        for i, row in enumerate(w["rows"][:7]):
            row["chunks_us"] = [start-5000+i, start+995000+i, start+996000+i]
        out = trace.analyze(w, 7)
        self.assertEqual(out["continuing"]["ge_1000_ms"], 7)
        self.assertEqual(out["continuing"]["shared"][0]["duration_ms"], 999.994)
        gap = out["streams"][0]["pauses"][0]
        self.assertEqual(gap["start_minus_ms"]["R_end"], -5)
        self.assertIn("R_end", gap["contains"])
        self.assertEqual(out["windows"]["R_end_to_A_first"]["shared_ms"],
                         out["windows"]["R_end_to_A_first"]["signed_ms"])
        self.assertEqual(out["windows"]["A_end_to_B_first"]["shared_ms"], 0)


if __name__ == "__main__":
    unittest.main()
