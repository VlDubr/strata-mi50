"""CPU-only checks of the DS4_MI50_IQ17 emitter and of the engine hook (no GPU, no hipcc)."""
from pathlib import Path
import re
import unittest

if __package__:
    from . import mi50_iq17 as p
else:
    import mi50_iq17 as p

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
SRC = ENGINE / "src/dsv41_mi50"


class Iq17(unittest.TestCase):
    def test_emit_compares_only_the_two_production_paths(self):
        text = p.source(ENGINE)
        trial = text[text.index("std::vector<Trial> cases ="):text.index("constexpr size_t cols")]
        self.assertIn('{"expert13", selected<T, NE>, {}}', trial)
        self.assertIn('{"down17", iq17<T, NE>, {}}', trial)
        self.assertNotIn("production", trial)
        self.assertNotIn("iq17-d", text)
        self.assertNotIn("gate17", text)
        self.assertNotIn("launch_gate17", text)
        self.assertNotIn("test<kIQ2_XXS>", text)
        self.assertNotIn("test<kIQ2_XS>", text)
        self.assertIn('test<kQ3_K>("Q3_K", samples, launches);', text)
        self.assertIn('setenv("DS4_MI50_IQ17", "1", 1);', text)
        self.assertIn("mi50_iq17::launch_expert<T, NE>", text)
        # the header is pasted once, before the runner
        self.assertEqual(text.count("namespace mi50_iq17 {"), 1)
        self.assertLess(text.index("namespace mi50_iq17 {"), text.index("#define QUAD_ONLY"))
        self.assertNotIn("#pragma once", text[text.index("namespace mi50_iq17 {") - 200:])

    def test_default_off_and_single_hook(self):
        header = (SRC / "ds4_iq17_expert.hpp").read_text(encoding="utf-8")
        self.assertIn("v[0] == '1' && !v[1]", header)
        self.assertIn("if (enabled())", header)
        self.assertEqual(header.count("std::getenv"), 1)
        for knob in ("DS4_MI50_IQ17_GATE_D", "DS4_MI50_IQ17_DOWN_D", "depth("):
            self.assertNotIn(knob, header)
        cu = (SRC / "ds4_iq.cu").read_text(encoding="utf-8")
        self.assertEqual(cu.count("mi50_iq::launch_expert13<"), 0)
        self.assertEqual(cu.count("mi50_iq17::launch_expert<"), 4)
        self.assertLess(cu.index('#include "ds4_expert13.inc"'), cu.index('#include "ds4_iq17_expert.hpp"'))
        # the decode hook stays behind the gfx906 runtime check and the perf13 switch
        self.assertIn("mi50_decode(2)", cu)

    def test_only_the_two_winning_down_specializations(self):
        header = (SRC / "ds4_iq17_expert.hpp").read_text(encoding="utf-8")
        self.assertIn("if constexpr (NE == 1) launch_down17<1, 3>(a, groups, s);", header)
        self.assertIn("else launch_down17<2, 1>(a, groups, s);", header)
        self.assertEqual(header.count("launch_down17<"), 2)
        self.assertNotIn("gate17", header)
        self.assertIn("if constexpr (T == kQ3_K)", header)
        self.assertIn("mi50_iq::launch_expert13<T, NE>(a, groups, s);", header)

    def test_kernels_keep_the_reference_arithmetic(self):
        header = (SRC / "ds4_iq17_expert.hpp").read_text(encoding="utf-8")
        ref = (SRC / "ds4_expert13.inc").read_text(encoding="utf-8")
        for line in ("const float next = fmaf(dx, __fmul_rn(d, (float) dot), even[i]);",
                     "float v = odd[i] + even[i];",
                     "const int dot = part + __builtin_amdgcn_mov_dpp(part, 0x12c, 15, 15, false);",
                     "sign = __builtin_amdgcn_perm(0, 0xFC, (high >> ib) & 0x01010101u);",
                     "const int a0 = __dp4a(q1, act.y, __dp4a(q0, act.x, 0));",
                     "const int a1 = __dp4a(q3, act.w, __dp4a(q2, act.z, 0));"):
            self.assertIn(line, header)
            self.assertIn(line, ref)

    def test_launch_geometry_matches_launch_expert13(self):
        ref = (SRC / "ds4_expert13.inc").read_text(encoding="utf-8")
        header = (SRC / "ds4_iq17_expert.hpp").read_text(encoding="utf-8")
        self.assertIn("dim3(kDim / 16, groups), 256", ref)
        self.assertIn("dim3(kDim / 16, groups), 256", header)
        self.assertIn("__launch_bounds__(256) down17(", header)
        self.assertIn("T == kIQ2_XS && NE == 2 ? 512 : 256", ref)
        self.assertNotIn("T == kIQ2_XS && NE == 2 ? 512 : 256", header)
        self.assertIsNotNone(re.search(r"NE == 1, true>", ref))

    def test_forbidden_files_untouched_by_name(self):
        header = (SRC / "ds4_iq17_expert.hpp").read_text(encoding="utf-8")
        self.assertNotIn("ds4_model", header)
        self.assertNotIn("ds4_kernels", header)


if __name__ == "__main__":
    unittest.main()
