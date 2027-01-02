"""Synthetic tests for the EgReader scale publication."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import egscale17 as audit


def fixture():
    # Build records independently of the validator's schedule iterator.
    plans = [[8,16,64,32],[16,32,8,64],[32,64,16,8],[64,8,32,16],
             [16,32,64,48],[32,48,16,64],[48,64,32,16],[64,16,48,32]]
    records = []
    for i, block in enumerate(plans):
        for base in ([1840,1820] if i % 2 else [1820,1840]):
            n = {1820:4096,1840:32768}[base]
            seed = base+i
            for number, threads in enumerate(block,1):
                for visit in range(2 if i in (0,4) else 1):
                    wall = {16:[1,2,100,101,10,15,20,25][i],
                            8:[2,4,50,101][i%4],48:[20,30,40,50][i%4]}.get(threads,9)
                    disk = 4096*(n+i)
                    cpu = 7+i
                    if visit:
                        wall = 0.712346
                        disk = 0 if threads == 16 else 4096
                        cpu = 0 if i == 0 else 1
                    item = dict(reader="EgReader",mode="buffered",sample=False,noatime=True,
                                seed=seed,threads=threads,active=threads-visit,rows=n,verified=256,
                                revisit=bool(visit),cross_512=n//4,cross_4096=audit.CROSS[seed][number-1],
                                wall_ms=round(wall,4),rows_s=round(1000*n/wall,2),user_ms=cpu/4,
                                system_ms=.75*cpu,cpu_ms=cpu,read_bytes=disk,write_bytes=0,
                                bytes_row=round(disk/n,3),amplification=round(disk/(144*n),5),
                                rchar=144*n,logical_bytes=144*n,syscr=n,raw_syscr=n+1,raw_rchar=144*n+123,
                                initial=[57000,84000,0],peak=[58000,85000,0],final=[59500,86000,0])
                    item["pass"] = number
                    records.append(item)
    return records


class Scale(unittest.TestCase):
    def test_schedule(self):
        rows = fixture()
        self.assertEqual(len(rows),80)
        self.assertEqual(sum(r["revisit"] for r in rows),16)
        self.assertEqual(len(audit.report(rows)),20)
        for i,j in [(0,1),(15,16),(23,24),(39,40),(79,78)]:
            shuffled = rows.copy()
            shuffled[i],shuffled[j] = shuffled[j],shuffled[i]
            with self.assertRaises(ValueError):
                audit.report(shuffled)
        for bad in (rows[:79],rows+rows[:1],rows[:1]+rows[:79]):
            with self.assertRaises(ValueError):
                audit.report(bad)

    def test_matched_reference(self):
        groups = {(g["rows"],g["revisit"],g["threads"]):g for g in audit.report(fixture())}
        for n,base in [(4096,1820),(32768,1840)]:
            small = groups[n,False,8]
            large = groups[n,False,48]
            self.assertEqual(small["seeds"], list(range(base,base+4)))
            self.assertEqual(large["seeds"], list(range(base+4,base+8)))
            self.assertEqual(small["median"]["wall_ms"],27)
            self.assertEqual(small["vs16"]["wall_ms"],
                             dict(median_delta=.5,median_ratio=1.5,defined=4,lower=1))
            self.assertEqual(large["vs16"]["wall_ms"]["median_ratio"],2)
            self.assertEqual(groups[n,False,32]["pairs"],8)
            self.assertEqual(groups[n,True,48]["pairs"],1)
            revisit = groups[n,True,64]
            self.assertEqual(revisit["pairs"],2)
            self.assertEqual(revisit["vs16"]["read_bytes"],
                             dict(median_delta=4096,median_ratio=None,defined=0,lower=0))
            self.assertEqual(revisit["vs16"]["cpu_ms"]["defined"],1)
            self.assertEqual(revisit["vs_first_same_pass"]["read_bytes"]["defined"],2)
            self.assertAlmostEqual(revisit["vs_first_same_pass"]["wall_ms"]["median_ratio"],.7123/9)
            self.assertEqual(groups[n,False,16]["vs16"]["wall_ms"]["median_delta"],0)

    def test_bad_values(self):
        rows = fixture()
        self.assertEqual(rows[0]["cross_4096"],138)
        bad = dict(mode="direct",reader="fake",sample=0,noatime=1,verified=255,active=9,
                   revisit=0,threads=16,seed=1821,rows=32768,cross_512=1023,cross_4096=139,
                   wall_ms=0,rows_s=1000,user_ms=-1,system_ms=float("inf"),cpu_ms=7.0002,
                   read_bytes=True,write_bytes=1,logical_bytes=0,syscr=4097,rchar=123,
                   raw_syscr=4096,raw_rchar=144*4096,bytes_row=4096.001,amplification=28.44446,
                   initial=[60000,80000,0],peak=[66000,84000,0],final=[57000,85000,1],
                   unknown=1)
        for k,v in bad.items():
            with self.subTest(field=k),self.assertRaises(ValueError):
                audit.report([dict(rows[0],**{k:v})]+rows[1:])
        for patch_row in (dict(active=0),dict(peak=[58000,92000,0]),
                          dict(final=[1,2,False]),dict(raw_rchar=144*4096+1024),
                          dict(wall_ms=float("nan")),dict(write_bytes=False)):
            with self.assertRaises(ValueError):
                audit.report([dict(rows[0],**patch_row)]+rows[1:])
        del rows[-1]["verified"]
        with self.assertRaises(ValueError):
            audit.report(rows)

    def test_cli(self):
        data = "".join(json.dumps(r)+"\n" for r in fixture())
        for args in (["--table"],["--table","custom"],[]):
            with patch.object(Path,"read_text",return_value=data),patch.object(sys,"argv",["test"]+args), \
                    redirect_stdout(StringIO()) as out:
                audit.main()
            if args:
                self.assertEqual(out.getvalue().count("immediate revisit"),2)
                self.assertIn("-/0",out.getvalue())
            else:
                self.assertEqual(len(json.loads(out.getvalue())),20)
        for text in [data[:-1], data.replace('{"reader":','{"reader":"private","reader":',1),
                     '{"private": 1}\n', 'private\n']:
            with patch.object(Path,"read_text",return_value=text),patch.object(sys,"argv",["test"]), \
                    redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                audit.main()
            self.assertNotIn("private",err.getvalue())


if __name__ == "__main__":
    unittest.main()
