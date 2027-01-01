#!/usr/bin/env python3
"""Replay the standalone sparse-projection probe's grids without a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

if __package__:
    from . import mi50_projection16 as probe, test_mi50_chunk14 as base
else:
    import mi50_projection16 as probe
    import test_mi50_chunk14 as base


def harness():
    src = probe.source()
    part = probe.base.part
    head = base.HEAD[:base.HEAD.index("struct SetArgs {")]
    stubs = base.STUBS.replace("prompt_light", "row_light16").replace("prompt_tile", "row_tile16")
    stubs = stubs.replace("    last = op;", "    assert(a.bounds == active && a.n_exp == live_count);\n    last = op;")
    args = part(src, "struct SetArgs {", "constexpr int kWarps")
    return "\n".join((
        head, "using cudaStream_t = void*;", args,
        args.replace("SetArgs", "Previous").replace(", expert0 = 0", ""),
        "static_assert(sizeof(Previous) == sizeof(SetArgs));",
        "static_assert(offsetof(Previous,h) == offsetof(SetArgs,h));",
        part(src, "struct LightBuf {", "template <int T, bool GU>\nvoid launch_light("),
        part(src, "constexpr int Origin =", "\n"),
        "namespace mi50_iq {", "constexpr int kDim = 5120, kFf = 2304;",
        "int prompt_mode() {return 3;} int prompt14_mode() {return 3;} int tile_mode() {return 3;}",
        part(src, "enum class PromptQ8", "\n"), stubs,
        part(src, "template <int T, bool GU, int RM>\nvoid launch_set_tile16(", "#define OK(expr)"),
        part(src, "using namespace mi50_iq;\nconstexpr int N =", "template<class T>"),
        TEST.replace("@GROUPS@", probe.GROUPS).replace("@LIGHT@", probe.LIGHT).replace("@TILE@", probe.TILE),
    ))


TEST = r"""
int* upload(std::vector<int>& src) { return src.data(); }
int main() {
    SetArgs a{};
    a.row0 = 19; a.n_embd = kDim; a.n_ff = kFf; a.n_exp = N; a.skip_le = 16;
    @GROUPS@
        last = {};
        compact<kIQ2_XS,true>(a,nullptr,nullptr);
        assert(last.gate && last.rows == (group.tile ? 24 : 8));
        last = {};
        compact<kQ3_K,false>(a,nullptr,nullptr);
        assert(!last.gate && last.rows == (group.tile ? 24 : 8));
        a.expert0 = Origin;
        a.bounds = active;
        int j = 0;
        for (int i = 0; i < N; ++i) {
            if (!rows[i] || rows[i] >= 24 || (rows[i] > 16) != group.tile) continue;
            assert(j < live_count);
            dim3 blockIdx(0,j,j);
            if (group.tile) {
                @TILE@
                assert(e == i && lo == bounds[i]-a.row0 && count == rows[i]);
            } else {
                @LIGHT@
                assert(e == i && start == bounds[i] && count == rows[i]);
            }
            ++j;
        }
        assert(j == live_count);
    }
}
"""


class TestProjection16(unittest.TestCase):
    @unittest.skipUnless(shutil.which(base.CXX), "requires a C++17 compiler")
    def test_grid(self):
        with tempfile.TemporaryDirectory(prefix="strata-projection16-") as tmp:
            path = Path(tmp) / "probe"
            src = path.with_suffix(".cpp")
            src.write_text(harness(), encoding="utf-8")
            if Path(base.CXX).stem.lower() == "cl":
                path = path.with_suffix(".exe")
                args = ["/nologo", "/std:c++17", "/EHsc", "/utf-8", str(src), "/Fe:" + str(path)]
            else:
                args = ["-O1", "-std=c++17", str(src), "-o", str(path)]
                if os.environ.get("UBSAN") == "1":
                    args += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([base.CXX, *args], cwd=tmp, check=True)
            subprocess.run([str(path)], timeout=30, check=True)


if __name__ == "__main__":
    unittest.main()
