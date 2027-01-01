#!/usr/bin/env python3
"""Check the MI50 prompt router dispatch and CPU simulation of the HIP tiles."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CXX = os.environ.get("CXX", "c++")
ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "engine/src/dsv41_mi50/ds4_kernels.cu"


def harness():
    src = KERNELS.read_text(encoding="utf-8")
    start = src.index("static bool mi50_wave64(")
    prompt = src.index("static bool mi50_prompt_router(")
    attn = src.index("static bool mi50_decode_attention(")
    header = KERNELS.with_suffix(".cuh").read_text(encoding="utf-8")
    rows = header[header.index("struct AttnRows {"):header.index("void sparse_attn(")]
    return (PRELUDE + rows + src[start:src.index("\n}", prompt) + 2]
            + src[attn:src.index("\n}", attn) + 2] + CHECK)


PRELUDE = r"""
#include <cassert>
#include <initializer_list>
#include <cstdint>
#include <cstdlib>
#include <cstring>

constexpr int cudaSuccess = 0, kWin = 16;
int device = 0;
int queries = 0;
struct cudaDeviceProp { char gcnArchName[32]; int warpSize = 64; };
int cudaGetDevice(int* d) { *d = device; return device < 0; }
int cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    ++queries;
    if (d == 4) return 1;
    if (d == 5) { p->warpSize = 32; d = 3; }
    const char* names[] = {"gfx906:sramecc+", "gfx1100", "gfx9060", "gfx906"};
    std::strcpy(p->gcnArchName, names[d]);
    return 0;
}
"""

CHECK = r"""
int main(int argc, char**) {
    alignas(16) float w[4], x[4];
    auto decode = [&](int t) { return mi50_decode_router(w, x, 384, 5120, t, 1024); };
    AttnRows ar{};
    ar.nwin[0] = 128; ar.nwin[1] = 1;
    ar.nsel[0] = 512;
    ar.win0[0] = 1;
    auto attention = [&](int t) { return mi50_decode_attention(ar, 64, 512, t, 512, 129); };
    for (int t : {-1, 0, 3, 96}) assert(!decode(t) && !attention(t));
    assert(!mi50_decode_router(w+1, x, 384, 5120, 1, 1024));
    assert(!mi50_decode_router(w, x+1, 384, 5120, 1, 1024));
    assert(!mi50_decode_router(w, x, 32, 5120, 1, 64));
    assert(!mi50_decode_router(w, x, 384, 4096, 1, 1024));
    assert(!mi50_decode_router(w, x, 384, 5120, 1, 384));
    assert(!mi50_decode_attention(ar, 32, 512, 1, 512, 129));
    assert(!mi50_decode_attention(ar, 64, 256, 1, 512, 129));
    assert(!mi50_decode_attention(ar, 64, 512, 1, 511, 129));
    assert(!mi50_decode_attention(ar, 64, 512, 1, 512, 128));
    ar.gen = 1; assert(!attention(1)); ar.gen = 0;
    for (int i : {-1, 513}) { ar.nsel[1] = i; assert(!attention(2)); }
    ar.nsel[1] = 0;
    for (int i : {0, 129}) { ar.nwin[1] = i; assert(!attention(2)); }
    ar.nwin[1] = 1;
    ar.win0[1] = -1; assert(!attention(2)); ar.win0[1] = 0;
    auto enabled = [&](int t) { return mi50_prompt_router(w, x, 384, 5120, t, 1024); };
    if (argc == 1) {
        assert(!enabled(637) && !decode(1) && !attention(2) && queries == 0);
        return 0;
    }
    for (int n : {0, 1, 16, 95, 4097}) assert(!enabled(n));
    assert(!mi50_prompt_router(w + 1, x, 384, 5120, 637, 1024));
    assert(!mi50_prompt_router(w, x + 1, 384, 5120, 637, 1024));
    assert(!mi50_prompt_router(w, x, 383, 5120, 637, 1024));
    assert(!mi50_prompt_router(w, x, 384, 4096, 637, 1024));
    assert(!mi50_prompt_router(w, x, 384, 5120, 637, 384));
    assert(queries == 0);
    for (device = -1; device < 5; ++device) {
        const bool ok = device == 0 || device == 3;
        for (int t : {96, 637, 4096}) assert(enabled(t) == ok);
    }
    assert(queries == 7); // four devices plus three failed property reads
    device = 0;
    assert(enabled(637) && queries == 8);
    for (device = -1; device < 6; ++device) {
        const bool ok = device == 0 || device == 3;
        for (int t : {1, 2}) {
            assert(decode(t) == ok);
            assert(attention(t) == (ok && argc == 2));
            assert(mi50_decode_attention(ar, 64, 512, t, 512, 0) == (ok && argc == 2));
        }
    }
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class RouterTest(unittest.TestCase):
    def test_device_shape_and_opt_in(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "dispatch"
            subprocess.run([CXX, "-std=c++17", "-x", "c++", "-", "-o", str(exe)],
                           input=harness(), text=True, check=True)
            for mode in ("", "0", "10", "1"):
                with self.subTest(mode=mode):
                    args = [exe, "enabled"] if mode == "1" else [exe]
                    env = dict(os.environ, DS4_MI50_ROUTER=mode, DS4_MI50_ROUTE_DECODE=mode,
                               DS4_MI50_ATTN_DECODE=mode)
                    env.pop("DS4_ATTN_PRE", None)
                    subprocess.run(args, check=True, env=env)
                    if mode == "1":
                        subprocess.run([*args, "pre"], check=True, env=dict(env, DS4_ATTN_PRE="8"))

    def test_full_and_partial_token_tiles(self):
        result = subprocess.run([sys.executable, "-B", str(ROOT / "tools/mi50_router_tune.py"),
                                 "--root", str(ROOT), "--host", "--cxx", CXX],
                                text=True, stdout=subprocess.PIPE, check=True)
        for t in (8, 9):
            self.assertIn(f"T={t}, 36 variants exact over {t*384} scores and all guard words", result.stdout)


if __name__ == "__main__":
    unittest.main()
