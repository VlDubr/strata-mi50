"""Synthetic full-schedule checks for egprobe17s.py. No device or weight access."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import sys
import unittest
from unittest.mock import patch

import egprobe17s as probe


def cycle(seed, n, revisit):
    rows = []
    for i in range(1, 5):
        direct = i in (2, 3)
        wide = n//4
        pages = n//32 + i
        size = 512*(n+wide) if direct else 144*n
        disk = size if direct else (0 if revisit else 4096*(n+pages))
        actual_ms = 9.0004*i + seed%3
        rows.append(dict(mode="direct" if direct else "buffered", rows=n, threads=16,
                         cross_512=wide, cross_4096=pages, wall_ms=round(actual_ms, 3),
                         rows_s=round(n*1000/actual_ms, 2), user_ms=1.125, system_ms=i,
                         cpu_ms=i+1.125, read_bytes=disk, bytes_row=round(disk/n, 3),
                         amplification=round(disk/(144*n), 4), rchar=size, syscr=n,
                         raw_syscr=n+1, raw_rchar=size+103, **{"pass": i}))
    return dict(seed=seed, revisit=revisit, verified=256, sample=False, mem_align=512, off_align=512,
                initial=[55000, 80500, 0], peak=[56800, 81000, 0], final=[57000, 81500, 0], runs=rows)


def fixture():
    sequence = [(4096, 1701), (16384, 1702), (50000, 1703), (50000, 1704),
                (16384, 1705), (4096, 1706), (4096, 1707), (16384, 1708), (50000, 1709)]
    result = []
    for n, seed in sequence:
        result.append(cycle(seed, n, False))
        if seed <= 1703:
            result.append(cycle(seed, n, True))
    return result


class TestProbe(unittest.TestCase):
    def test_schedule(self):
        report = probe.report(fixture())
        self.assertEqual(len(report["cycles"]), 12)
        self.assertEqual(probe.table(report).count("NA"), 3)
        self.assertEqual([g["cycles"] for g in report["groups"]], [3, 1]*3)
        self.assertEqual([g["seeds"] for g in report["groups"]][::2],
                         [[1701, 1706, 1707], [1702, 1705, 1708], [1703, 1704, 1709]])
        c, warm = report["cycles"][:2]
        self.assertEqual(c["direct"]["syscr"], 8192)
        self.assertEqual(c["buffered"]["cpu_ms"], 7.25)
        self.assertAlmostEqual(c["direct_over_buffered"]["rchar"], 640/144)
        self.assertEqual(c["direct"]["accounted_fraction"], 1)
        self.assertEqual(warm["buffered"]["below_reference_passes"], 2)
        self.assertIsNone(warm["direct_over_buffered"]["read_bytes"])
        self.assertEqual(report["groups"][1]["direct_over_buffered"]["read_bytes"],
                         dict(median=None, defined=0))
        self.assertEqual(report["same_seed_repeats"][0]["revisit_over_first"]["buffered"]["read_bytes"], 0)
        self.assertEqual(report["groups"][0]["max_peak_C"], [56.8, 81])
        self.assertEqual(warm["temperatures_C"]["final"], [57, 81.5])

    def test_ratio_of_sums_then_median(self):
        data = fixture()
        for index, milliseconds in zip((0, 8, 9), ((1, 10, 10, 9), (50, 5, 5, 50), (100, 450, 450, 200))):
            for r, value in zip(data[index]["runs"], milliseconds):
                r.update(wall_ms=value, rows_s=round(r["rows"]*1000/value, 2))
        summary = probe.report(data)["groups"][0]
        self.assertEqual(summary["direct_over_buffered"]["wall_ms"], dict(median=2, defined=3))

    def test_partial_overhead_and_cache(self):
        data = fixture()
        r = data[0]["runs"][0]
        disk = 4096*1234
        r.update(read_bytes=disk, bytes_row=disk/4096, amplification=round(disk/(4096*144), 4),
                 syscr=4097, raw_syscr=4098)
        out = probe.report(data)["cycles"][0]["buffered"]
        self.assertEqual(out["below_reference_passes"], 1)
        self.assertLess(out["accounted_fraction"], 1)
        self.assertEqual(out["syscr"], 8193)

    def test_reject(self):
        data = fixture()
        for invalid in (data[:-1], data[::-1], data + data[-1:]):
            with self.assertRaises(ValueError):
                probe.report(invalid)
        for obj, bad in [
            (data[0], dict(seed=1702, verified=255, sample=0, revisit=0, off_align=4096,
                           initial=[57000, 81000, 0], peak=[66000, 82000, 0], final=[57000, 80000, 1],
                           runs=data[0]["runs"][:3])),
            (data[1]["runs"][1], dict(cross_4096=50, mode="buffered", threads=8, rows=0, cross_512=0,
                                      wall_ms=0, rows_s=999, rchar=1, syscr=1, cpu_ms=2, system_ms=-1,
                                      read_bytes=-1, bytes_row=1, amplification=float("nan"),
                                      raw_syscr=5000, raw_rchar=False, **{"pass": True}))]:
            for key, value in bad.items():
                with self.subTest(key=key):
                    old = obj[key]
                    obj[key] = value
                    with self.assertRaises(ValueError):
                        probe.report(data)
                    obj[key] = old

    def test_cli(self):
        stream = "".join(json.dumps(r)+"\n" for r in fixture())
        with patch.object(sys, "argv", ["egprobe17s.py", "--summary"]), \
                patch.object(probe.Path, "open", return_value=StringIO(stream)), redirect_stdout(StringIO()) as out:
            probe.main()
        self.assertNotIn("cycles", json.loads(out.getvalue()))
        for malformed in (stream[:-6], '{"seed":1,"seed":2}\n'):
            with patch.object(sys, "argv", ["egprobe17s.py"]), \
                    patch.object(probe.Path, "open", return_value=StringIO(malformed)), \
                    redirect_stderr(StringIO()), redirect_stdout(StringIO()) as out:
                with self.assertRaises(SystemExit) as ex:
                    probe.main()
            self.assertEqual(ex.exception.code, 2)
            self.assertEqual(out.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
