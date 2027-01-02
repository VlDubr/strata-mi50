#!/usr/bin/env python3
"""Offline protocol tests with synthetic transcripts."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import gemvbench17 as bench


def mock_moe(g):
    return [f"gpu={g} type={typ} n={n} base_us=100.000 fused_us=75.000 saving_pct=+25.00"
            for typ in (16,17,22) for n in (24,39,95,110,247,457,762,1024)] + [
                f"PASS moe17m gfx906 gpu={g} exact=48/48"]


def mock_q8(g,extra=False):
    lines = [f"q8v17r gpu={g} q8proj=3 bytes=9748480"]
    if extra:
        return lines+[f"PASS q8v17w gpu={g} q8proj=3 groups=90 paths=4 dequant=16 guards=0"]
    for seed in (1214+17017*g,935101+17017*g):
        def add(mode,t,nj):
            lines.append(f"timing what={mode} T={t} nj={nj} seed={seed} base_us=100.00000 "
                         "alt_us=90.00000 abba_pct=12.0000 baab_pct=8.0000")
        for name in ("wqa_fp16","wkv_fp16"):
            add(name,0,1)
        for nj in (2,3,4):
            for t in (1,2,4,8):
                for name in ("128x1u1","128x1u5","256x1u5","128x2u1","64x2u5"):
                    if t!=8 or name!="64x2u5":
                        add(name,t,nj)
    return lines+[f"PASS q8v17r gpu={g} q8proj=3 timings=118 guards=0"]


class Protocol(unittest.TestCase):
    def reject(self,parse,lines,changes):
        for old,new in changes:
            with self.subTest(old=old,new=new),self.assertRaises(ValueError):
                text="\n".join(lines)
                self.assertIn(old,text)
                parse(text.replace(old,new,1).splitlines())

    def test_moe(self):
        lines=mock_moe(1)
        check=lambda x: bench.moe(x,1)
        self.assertEqual(len(check(lines)),24)
        self.reject(check,lines,[("gpu=1","gpu=3"),("type=16","type=22"),("n=39","n=24"),
            ("+25.00","+25.01"),("+25.00","-25.00"),("100.000","nan"),("75.000","0.000"),
            ("48/48","47/48"),("PASS","FAIL")])
        with self.assertRaises(ValueError):
            check(lines[:-1])
        # Plausible independent quantization of three printed values.
        lines[0]=lines[0].replace("100.000","10.000").replace("75.000","7.500").replace("+25.00","+25.01")
        check(lines)

    def test_q8(self):
        lines=mock_q8(0)
        check=lambda x: bench.q8(x,0)
        flag,data=check(lines)
        self.assertEqual((flag,len(data)),(3,118))
        self.assertAlmostEqual(data["128x1u1",1,2,1214].pct,10.)
        self.assertEqual(data["128x1u1",1,2,1214].floor,8.)
        self.reject(check,lines,[("bytes=9748480","bytes=0"),("q8proj=3","q8proj=0"),
            ("timings=118","timings=119"),("guards=0","guards=1"),("seed=935101","seed=1214"),
            ("nj=3","nj=2"),("128x1u5","128x1u1"),("128x2u1","64x2u5"),
            ("base_us=100.00000","base_us=0.00000"),("90.00000","inf"),
            ("abba_pct=12.0000","abba_pct=100.0000"),("baab_pct","abba_pct")])
        for bad in (lines[:-1],lines+lines,lines[:1]+lines[2:]):
            with self.assertRaises(ValueError):
                check(bad)

    def test_replay(self):
        lines=mock_q8(3,True)
        check=lambda x: bench.q8(x,3,True)
        self.assertEqual(check(lines),(3,{}))
        self.reject(check,lines,[("groups=90","groups=89"),("dequant=16","dequant=8"),
                                 ("paths=4","paths=3"),("guards=0","guards=1"),
                                 ("PASS q8v17w","PASS q8v17r")])

    def test_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def write(tag,g,lines):
                (root/f"p17-{tag}-{g}.log").write_bytes(("\r\n".join(lines)+"\r\n").encode())
            for g in range(4):
                write("moe17m",g,mock_moe(g))
            for g in (0,2):
                write("q8v17r",g,mock_q8(g))
            out=io.StringIO()
            with contextlib.redirect_stdout(out):
                bench.report(bench.load(root))
            self.assertIn("missing=[1, 3]",out.getvalue())
            self.assertIn("Q8 candidate 64x2u5 T=2 nj=2 n=4",out.getvalue())
            with self.assertRaises(ValueError):
                bench.load(root,require_all=True)
            for g in (1,3):
                write("q8v17r",g,mock_q8(g))
            with self.assertRaises(ValueError):
                bench.load(root,require_all=True,require_w=True)
            for g in range(4):
                write("q8v17w",g,mock_q8(g,True))
            bench.load(root,require_all=True,require_w=True)
            write("q8v17r",1,[s.replace("q8proj=3","q8proj=1") for s in mock_q8(1)])
            with self.assertRaises(ValueError):
                bench.load(root)


if __name__=="__main__":
    unittest.main()
