#!/usr/bin/env python3
"""Check both sides of the actual MI50 chunk hand-off across the candidate cutoff."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

CXX = os.environ.get("CXX", "c++")
SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def harness():
    s = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
    h = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")
    start = s.index("    Xfer chunk_xfer(")
    assert "chunk_xfer(a.hand[slot], c, T, false, il, p0 + T)" in s
    assert "chunk_xfer(c.hand[slot], c, T, true, il + 1, p0 + T)" in s
    return (HEAD + h[h.index("struct Xfer {"):h.index("void xfer_put(")]
            + MODEL + s[start:s.index("\n    }", start) + 6] + TEST)


HEAD = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>
"""

MODEL = r"""
struct Chunk { int h[2], pre[2], topk[2], cand[2]; };
struct Model {
    bool trim_chunk_cand = false;
    struct { int hc = 4, dim = 5120, cand_src = 20, cand_topk = 2048, cand_blk = 8; } g;
    size_t topk_stride() const { return 512; }
    size_t cand_stride() const { return g.cand_topk; }
"""

TEST = r"""
};
int main() {
    Model m;
    Chunk a{}, b{};
    std::vector<uint8_t> buf(768 * (4*5120+8+512+2048) * 4);
    for (bool enabled : {false,true}) {
        m.trim_chunk_cand = enabled;
        for (int n : {1, 17, 767, 768}) {
            auto spill = m.chunk_xfer(buf.data(), a, n, true);
            assert(spill.n == 4);
            for (int layer : {1, 19, 20, 21, 28, 36}) {
                for (int end : {0, 768, 16383, 16384, 16385, 17151, 262144}) {
                    auto put = m.chunk_xfer(buf.data(), a, n, true, layer, end);
                    auto get = m.chunk_xfer(buf.data(), b, n, false, layer, end);
                    int keep = !enabled || !end || (layer > 20 && end > 16384) ? 4 : 3;
                    assert(put.n == keep && get.n == keep);
                    for (int i=0; i<keep; ++i) {
                        assert(put.src[i] == spill.src[i] && put.dst[i] == spill.dst[i]);
                        assert(put.dst[i] == get.src[i] && put.src[i] != get.dst[i]);
                        assert(put.bytes[i] == get.bytes[i] && put.bytes[i] == spill.bytes[i]);
                    }
                    if (keep == 3) assert(!put.bytes[3] && !get.bytes[3]);
                }
            }
        }
    }
    m.g.cand_topk = 32;
    assert(m.chunk_xfer(buf.data(), a, 17, true, 21, 257).n == 4);
    assert(m.chunk_xfer(buf.data(), a, 17, true, 21, 256).n == 3);
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class HandoffTest(unittest.TestCase):
    def test_transport(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "handoff"
            flags = ["-std=c++17", "-O1"]
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([CXX, *flags, "-x", "c++", "-", "-o", str(exe)], input=harness(), text=True, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
