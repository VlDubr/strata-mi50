#!/usr/bin/env python3
"""Check sparse prompt attention dispatch, slab offsets and scratch reuse."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

CXX = os.environ.get("CXX", "c++")
SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def harness():
    source = (SRC / "ds4_kernels.cu").read_text(encoding="utf-8")
    header = (SRC / "ds4_kernels.cuh").read_text(encoding="utf-8")
    inc = (SRC / "ds4_att14.inc").read_text(encoding="utf-8")

    def function(text, start):
        begin = text.index(start)
        return text[begin:text.index("\n}", begin) + 2] + "\n"

    return (HEAD + header[header.index("struct AttnScratch {"):header.index("void sparse_attn(")]
            + function(source, "static bool mi50_prompt_attention(")
            + "namespace mi50_att14 {\n" + function(inc, "inline int rows(") + "}\n"
            + MOCK + function(source, "static void mi50_prompt_attn_launch(") + TEST)


HEAD = r"""
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstdint>
#include <cstring>
constexpr int kWin = 16;
bool supported = true;
bool mi50_wave64() {return supported;}
"""


MOCK = r"""
using cudaStream_t = int;
constexpr int kStage = 16, kThreads = 256;
int cdiv(int x, int y) { return (x + y - 1) / y; }
struct dim3 {int x, y; dim3(int x, int y) : x(x), y(y) {}};
#define strata_ds4_launch(kernel, grid, block, sh, s, ...) kernel(grid, block, sh, s, __VA_ARGS__)

// Test the real host launch loop with synthetic kernels. The arrays only
// support pointer arithmetic. Nothing reads or writes their elements.
constexpr int T = 79, HQ = 64 * 512;
static float q[T * HQ], out[T * HQ], sink[64];
static uint16_t win[(128 + 512 + T) * 512], storage;
static uint8_t ckv;
static int ids[T * 512], first, cap;
static bool unpacked;
static AttnRows input;
void unpack_sel_kernel(dim3 grid, int block, int sh, int stream, const uint8_t* keys,
                       const int* sel, int stride, AttnRows part, int pitch, uint16_t* dst) {
    assert(!unpacked && input.R && block == 256 && sh == 0 && stream == 7);
    assert(grid.y == std::min(T - first, kWin));
    assert(grid.x == cdiv(part.nsel[grid.y - 1], kStage));
    assert(keys == &ckv && sel == ids + first * 512 && stride == 512);
    assert(!part.gen && pitch == cap && dst == &storage);
    unpacked = true;
}
namespace mi50_att14 {
template<bool Full>
void prompt(dim3 grid, int block, int sh, int stream, const float* query, const uint16_t* window,
            const uint16_t* kv, int pitch, AttnRows part, const float* bias, float scale, float* dst) {
    const auto end = input.p0 + input.t0 + first + 1;
    const bool full = input.R && end >= 512 * input.R && cap == 512;
    assert(Full == full && block == 256 && sh == 0 && stream == 7);
    assert(grid.x == (full ? 16 : 32) && grid.y == std::min(T - first, kWin));
    assert(window == win + (full ? (input.t0 + first + 1) * 512 : 0));
    assert(query == q + first * HQ && dst == out + first * HQ && bias == sink && scale == .5f);
    assert(unpacked == (input.R != 0) && kv == &storage && pitch == cap && !part.gen);
    unpacked = false;
    first += grid.y;
}
}
"""


TEST = r"""
int main(int argc, char**) {
    const bool enabled = argc == 2;
    uint16_t data{};
    int idx{};
    AttnScratch scratch{&data, 16, 512};
    AttnRows ar{};
    ar.gen = 1; ar.kcap = 512; ar.win = 128; ar.R = 2;
    auto valid = [&](int T = 768, int h = 64, int d = 512, int stride = 512, int g = 0) {
        return mi50_prompt_attention(ar, h, d, T, stride, &scratch, &data, &idx, g);
    };
    assert(valid() == enabled);
    supported = false;
    assert(!valid());
    supported = true;
    for (int n : {-1, 0, 1, 2, 16, 4097}) assert(!valid(n));
    assert(!valid(768, 32) && !valid(768, 64, 128) && !valid(768, 64, 512, 511));
    for (int g : {-1, 1, 2, 4, 8}) assert(!valid(768, 64, 512, 512, g));
    auto buffers = [&](const AttnScratch* scr, const uint16_t* keys, const int* selection) {
        return mi50_prompt_attention(ar, 64, 512, 768, 512, scr, keys, selection, 0);
    };
    assert(!buffers(nullptr, &data, &idx));
    assert(!buffers(&scratch, nullptr, &idx));
    assert(!buffers(&scratch, &data, nullptr));
    scratch.max_t = 15; assert(!valid()); scratch.max_t = 16;
    scratch.cap = 511; assert(!valid()); scratch.cap = 512;
    scratch.rows = nullptr; assert(!valid()); scratch.rows = &data;
    ar.gen = 0; assert(!valid()); ar.gen = 1;
    ar.kcap = 513; assert(!valid()); ar.kcap = 512;
    ar.win = 32; assert(!valid()); ar.win = 128;
    ar.R = -1; assert(!valid()); ar.R = 0;
    assert(buffers(&scratch, nullptr, nullptr) == enabled);
    ar.p0 = -1; assert(!valid()); ar.p0 = 0;
    ar.t0 = -1; assert(!valid()); ar.t0 = 0;
    ar.p0 = 0x80000000LL; assert(!valid()); ar.p0 = 0;
    ar.t0 = 65537; assert(!valid()); ar.t0 = 0;
    ar.R = 3; assert(!valid()); ar.R = 2;
    for (int ratio : {0, 1, 2})
    for (int pos : {0, 462, 511, 960, 1023, 250000})
    for (int start : {0, 7, 512})
    for (int pitch : {512, 640}) {
        input = ar; input.p0 = pos; input.t0 = start; input.R = ratio;
        first = 0; unpacked = false; cap = pitch;
        AttnScratch scr{&storage, kWin, pitch};
        mi50_prompt_attn_launch(q, win, ratio ? &ckv : nullptr, ratio ? ids : nullptr, 512,
                                input, sink, T, .5f, out, 7, &scr);
        assert(!unpacked && first == T);
    }
    for (int T : {17, 31, 32, 33, 95, 96, 512, 768, 4096})
    for (int ratio : {0, 1, 2})
    for (int pos : {0, 1, 63, 64, 126, 127, 128, 511, 1024, 8192, 250000})
    for (int slab : {0, 4, 32, 768}) {
        ar.p0 = pos; ar.t0 = slab; ar.R = ratio;
        assert(valid(T) == enabled);
        for (int first = 0; first < T; first += kWin) {
            AttnRows part{};
            int n = std::min(T - first, kWin), max_sel = 0;
            int most = mi50_att14::rows(part, ar, first, n);
            assert(!part.gen);
            for (int t = 0; t < n; ++t) {
                int i = first + t + slab;
                int off = std::max(ar.win - pos, i + 1);
                int ns = ratio ? std::min(ar.kcap, (pos + i + 1) / ratio) : 0;
                assert(part.win0[t] == off);
                assert(part.nwin[t] == ar.win + i - off + 1);
                assert(part.nsel[t] == ns);
                max_sel = std::max(max_sel, ns);
            }
            assert(most == max_sel && most <= scratch.cap);
            for (int t = n; t < kWin; ++t) assert(!part.nwin[t] && !part.nsel[t]);
        }
    }
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class PromptAttentionTest(unittest.TestCase):
    def test_device_shape_and_remainder(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "dispatch"
            flags = ["-std=c++17", "-O1"]
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([CXX, *flags, "-x", "c++", "-", "-o", str(exe)], input=harness(), text=True, check=True)
            for mode in ("", "0", "10", "1"):
                with self.subTest(mode=mode):
                    args = [exe, "enabled"] if mode == "1" else [exe]
                    subprocess.run(args, check=True, env=dict(os.environ, DS4_MI50_ATTN_PROMPT=mode))


if __name__ == "__main__":
    unittest.main()
