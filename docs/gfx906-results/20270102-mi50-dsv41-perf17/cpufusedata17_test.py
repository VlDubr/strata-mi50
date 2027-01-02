"""Synthetic benchmark transcripts only. Run with python -B."""
import contextlib
import io
import unittest
import cpufusedata17 as probe


def fixture():
    lines = []
    for seed, copies, gap in ((1214,16,0),(1214,1,0),(1214,16,300),
                              (5417,16,300),(5417,1,0),(5417,16,0),
                              (8003,1,0),(8003,16,0),(8003,16,300)):
        lines.append("cpufuse17s threads=16 available=16 rounds=10 calls=32 "
                     f"copies={copies} seed={seed} spin_us=20000 mxcsr=1f80 gap_us={gap}")
        for fmt in [16,17]:
            for t in (1,2):
                for mode in ("batch","pipeline"):
                    lines.append(f"trial format={fmt} T={t} mode={mode} parity={2*(copies+1)} "
                                 "base_us=300.0000 alt_us=294.0000 saved_pct=2.000 "
                                 "abba_pct=2.200 baab_pct=1.900 wins=7/10 base_p95=340.0000 alt_p95=335.0000")
        lines.append("PASS cpufuse17s cases=8")
    return "\n".join(lines)+"\n"


def decision(text, rc=0):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        ok = probe.report(*probe.parse(text), rc)
    return ok, out.getvalue()


class Check(unittest.TestCase):
    def test_complete(self):
        text = fixture().replace("\n","\r\n")
        self.assertEqual(len(probe.parse(text)[0]),72)
        ok, summary = decision(text)
        self.assertTrue(ok)
        self.assertIn("608th of 640",summary)
        self.assertIn("ENGINE_AB_ONLY",summary)
        for rc in (None,1,124):
            self.assertFalse(decision(text,rc)[0])

    def test_reject(self):
        text=fixture()
        for old,new in (("PASS cpufuse17s cases=8",""),("PASS","FAIL"),("rounds=10","rounds=2"),
                        ("calls=32","calls=24"),("available=16","available=8"),("1f80","3f80"),
                        ("seed=1214","seed=8003"),("gap_us=300","gap_us=0"),("parity=34","parity=4"),
                        ("T=2","T=1"),("mode=batch","mode=pipeline"),("format=16","format=17"),
                        ("saved_pct=2.000","saved_pct=3.000"),("7/10","5/10"),("7/10","7/8"),("7/10","11/10"),
                        ("340.0000","nan"),("335.0000","0.0000"),("baab_pct","abba_pct")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                probe.parse(text.replace(old,new,1))
        for bad in (text+text,text+"FAIL\n",text[:-10],""):
            with self.assertRaises(ValueError):
                probe.parse(bad)

    def test_one_seed_one_order_or_tail_veto(self):
        lines=fixture().splitlines()
        idx=81  # final seed, rotating + 300us gap, IQ2_XXS T1 batch
        self.assertIn("T=1 mode=batch",lines[idx])
        for old,new in (("baab_pct=1.900 wins=7","baab_pct=-0.500 wins=6"),
                        ("2.200","0.999"),("335.0000","340.0001")):
            changed=lines[:]
            changed[idx]=changed[idx].replace(old,new)
            ok, s=decision("\n".join(changed))
            self.assertFalse(ok)
            self.assertIn("pipeline comparator: MEETS_SCREEN",s)

    def test_comparator_separate(self):
        text=fixture().replace("mode=pipeline parity=34 base_us=300.0000 alt_us=294.0000 saved_pct=2.000 abba_pct=2.200",
                               "mode=pipeline parity=34 base_us=300.0000 alt_us=294.0000 saved_pct=2.000 abba_pct=0.200")
        ok,s=decision(text)
        self.assertTrue(ok)
        self.assertIn("pipeline comparator: HOLD",s)

    def test_order_and_majority(self):
        lines=fixture().splitlines()
        with self.assertRaises(ValueError):
            probe.parse("\n".join(lines[10:20]+lines[:10]+lines[20:]))
        self.assertTrue(decision(fixture().replace("7/10","6/10"))[0])
        self.assertTrue(decision(fixture().replace("7/10","10/10"))[0])
        text=fixture().replace("2.200 baab_pct=1.900 wins=7", "0.000 baab_pct=1.900 wins=5")
        self.assertFalse(decision(text)[0])

    def test_rounding(self):
        text=fixture().replace("300.0000 alt_us=294.0000 saved_pct=2.000",
                               "1.0000 alt_us=0.9800 saved_pct=2.005")
        probe.parse(text)
        with self.assertRaises(ValueError):
            probe.parse(text.replace("2.005","2.011"))

if __name__=="__main__":
    unittest.main()
