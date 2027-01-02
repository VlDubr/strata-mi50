#!/usr/bin/env python3
"""Exercise the actual MI50 Q/KV ring dispatch and device code without HIP."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import mi50_qkring17 as probe
from mi50_att17 import SRC, part


CXX = os.environ.get('CXX', 'c++')


def dispatch():
    model = (SRC / 'ds4_model.cu').read_text(encoding='utf-8')
    header = (SRC / 'ds4_kernels.cuh').read_text(encoding='utf-8')
    impl = (SRC / 'ds4_qkring17.inc').read_text(encoding='utf-8')
    ordinary = model[model.index('bool attn_core('):]
    multi = model[model.index('bool attn_core_multi('):]
    load = model[model.index('devs.resize(ids.size())'):]
    return (DISPATCH
            .replace('@TYPES@', part(header, 'struct Finish {', 'void finish(')
                     + part(header, 'struct RingMulti {', 'void ring_to_ext_multi('))
            .replace('@ARGS@', part(impl, 'namespace ring17 {', '__device__'))
            .replace('@LAUNCH@', impl[impl.index('bool qkring17('):])
            .replace('@FLAGS@', part(model, 'bool direct_pre =', 'cudaStream_t st ='))
            .replace('@LOAD@', part(load, '#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)',
                                    'CK(cudaStreamCreateWithFlags'))
            .replace('@ORDINARY@', part(ordinary, 'if (!ring_ready)', 'dump_sub(d, "kv_win"'))
            .replace('@MULTI@', part(multi, 'if (!ring_ready)', 'AttnRows ar;'))
            .replace('@LAYER@', part(model, 'bool batch = wp.nrow > 0 && batch_attn_enabled()',
                                     'if (NHL > 0) {\n            x3::MvJob j[16]')))


DISPATCH = r"""
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

constexpr int kWin = 16, kThreads = 256, kKvFp8 = 1;
constexpr int kv_row_bytes(int, int d) { return d + d/32; }
using cudaStream_t = int;
@TYPES@
@ARGS@
template<bool Multi> constexpr bool kernel = Multi;
}
static ring17::Args actual;
static std::string trace;
static void strata_ds4_launch(bool multi, int blocks, int threads, int, int stream, ring17::Args a) {
    assert(stream == 42 && threads == 256 && blocks == (multi ? 256 : 128) + a.T*64*a.rd/256);
    actual = a;
    trace += multi ? 'M' : 'F';
}
@LAUNCH@

struct Dev {
    @FLAGS@
    int id = 0;
    struct { int max_t = 16, cap = 512; } attn_scr;
    float qr[4], q[3*64*512], kvr[3*512];
    uint16_t ext[3*129*512];
};
struct cudaDeviceProp { const char* gcnArchName; int warpSize = 64; };
bool gate(const char* flag, const char* arch="gfx906", bool gguf=true, bool glm=false, bool dump_s=false) {
    if (flag) setenv("DS4_MI50_QKRING17", flag, 1);
    else unsetenv("DS4_MI50_QKRING17");
    Dev d;
    bool packed_replies = false, trim_chunk_cand = false;
    int i = 0, cudaSuccess = 0;
    auto mi50_index14_enabled = [] { return true; };
    auto cudaGetDeviceProperties = [&](cudaDeviceProp* p, int) { p->gcnArchName = arch; return 0; };
    struct { bool gguf; } pk{gguf};
    struct { bool glm5; } g{glm};
    @LOAD@
    return d.qkring17;
}

struct Seq { uint8_t* win; };
static uint8_t rings[3], bak[16*528];
static float norm, compressed, ordinary;
bool run(int T, int nrow, bool spec_win, int ratio, std::string mode) {
    trace.clear();
    static Dev d;
    d.qkring17 = mode != "off";
    d.attn_scr.cap = mode == "scratch" ? 128 : 512;
    int HD = mode == "width" ? 256 : 512, NHL = mode == "heads" ? 32 : 64;
    int D = 5120, H = 4, nm = mode == "split" ? 2 : 1, HQ = NHL*HD, s = 42, mi = 0, L0 = 0;
    struct {
        int rd = 64, win = 128, q_lora = 1536, cand_blk = 2, cand_topk = 1;
        float eps = 1.e-6f;
    } g;
    if (mode == "rd") g.rd = 96;
    if (mode == "win") g.win = 64;
    struct {
        bool mtp, ix_src, cand_src, uses_cand;
        int ratio, wq_b = 0, il = 1;
        uint8_t *win = rings, *ring_bak = bak;
        float* kv_norm = &norm;
    } l{mode == "mtp", true, true, mode == "restricted", ratio};
    const float* freqs = l.ratio ? &compressed : &ordinary;
    struct {
        int nrow, r0 = 5, rseq[3] = {2,1,0};
        int64_t rpos[3] = {127,262142,0};
    } wp{nrow};
    if (mode == "repeat") wp.rseq[1] = wp.rseq[0];
    if (mode == "negative") wp.rpos[1] = -1;
    int64_t p0 = mode == "overflow" ? INT32_MAX : 128;
    std::string err;
    auto win_rb = [] { return 528; };
    auto batch_attn_enabled = [&] { return mode != "no-batch"; };
    auto topk_stride = [] { return 512; };
    auto job = [](auto&&...) { return 1; };
    auto mv = [](Dev&, std::initializer_list<int>, std::string&) { trace += 'W'; return true; };
    auto dump_sub = [](auto&&...) {};
    auto finish = [](float*, int, int, int, Finish f, int) { trace += f.w ? 'K' : 'Q'; };
    auto attn_seq = [&](int, int, int seq) { return Seq{rings + (mode == "alias" ? 1 : seq)}; };
    auto attn_bound = [&](auto&) { return Seq{l.win}; };
    auto ring_to_ext = [](auto&&...) { trace += 'R'; };
    auto ext_to_ring = [](auto&&...) { trace += 'C'; };
    auto ring_to_ext_multi = ring_to_ext;
    auto ext_to_ring_multi = ext_to_ring;
    auto multi_put = [](auto&&...) { trace += 'P'; return true; };
    auto attn_core = [&](auto&, int, Dev&, int64_t p0, int T, int r0, auto&, Seq A,
                         std::string&, bool ring_ready, int, Finish*) {
        float* kvr = d.kvr + r0*HD;
        @ORDINARY@
        trace += 'A';
        return true;
    };
    auto attn_core_multi = [&](int, int, Dev&, int T, auto&, std::string&, bool ring_ready, Finish*) {
        Seq As[3];
        for (int t = 0; t < T; ++t) As[t] = attn_seq(L0, mi, wp.rseq[t]);
        @MULTI@
        trace += 'B';
        return true;
    };
    Finish deferred;
    Finish* pending = T == 2 ? &deferred : nullptr;
    bool wqb_ready = false;
    @LAYER@
    if (T == 2) assert((pending != nullptr) == (nrow == 0 || batch));
    if (ring_ready) {
        assert(actual.q == d.q && actual.kvr == d.kvr && actual.ext == d.ext);
        assert(actual.norm == &norm && actual.freq == freqs && actual.T == T && actual.rd == g.rd);
        assert(actual.backup == (spec_win ? bak + 5*528 : nullptr));
        assert(actual.pos[0] == (nrow ? 127 : p0) && actual.ring[0] == rings + (nrow ? 2 : 0));
        if (nrow == 2) assert(actual.pos[1] == 262142 && actual.ring[1] == rings+1);
    }
    return true;
}
int main() {
    assert(!gate(nullptr) && !gate("0") && !gate("2") && !gate("01"));
    assert(!gate("1","gfx9060") && !gate("1","gfx1100") && !gate("1","gfx906",false));
    assert(!gate("1","gfx906",true,true) && !gate("1","gfx906",true,false,true));
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    assert(gate("1") && gate("1","gfx906:xnack-"));
    for (int ratio : {0,1,2,128}) {
        for (bool spec : {false,true}) {
            assert(run(1,0,spec,ratio,"") && trace == "WFA");
            assert(run(2,0,spec,ratio,"") && trace == "WFA");
            assert(run(1,1,spec,ratio,"") && trace == "WFAP");
        }
        assert(run(2,2,false,ratio,"") && trace == "WMBP");
    }
#else
    assert(!gate("1"));
#endif
    for (auto mode : {"off","split","width","heads","rd","win","overflow"})
        assert(run(2,0,false,2,mode) && trace == "WQRKCA");
    assert(run(3,0,false,1,"") && trace == "WQRKCA");
    assert(run(1,0,false,0,"mtp") && trace == "WQRKA");
    for (auto mode : {"off","negative","alias","rd"})
        assert(run(2,2,false,2,mode) && trace == "WQRKCBP");
    assert(run(2,2,false,2,"repeat") && trace == "WQRKCAP");
    assert(run(2,2,false,2,"no-batch") && trace == "WQQRKCARKCAP");
    assert(run(2,2,true,2,"") && trace == "WQRKCARKCAP");
    for (auto mode : {"scratch","restricted"})
        assert(run(2,2,false,2,mode) && trace == "WQRKCARKCAP");
}
"""


@unittest.skipUnless(shutil.which(CXX), 'needs a C++17 compiler')
class QkRing17(unittest.TestCase):
    def test_kv_rounding_order(self):
        # A dynamically trip-counted finish_kernel accumulates in lane order.
        # On gfx906 the compiler can exchange the rounded and fused squares
        # when this two-element reduction is unrolled.
        ring = (SRC / 'ds4_qkring17.inc').read_text(encoding='utf-8')
        body = part(ring, '    float x[2], ss =', '    const float inv =')
        code = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
static float run(float* kvr) {
    struct { float* kvr; } a{kvr};
    constexpr int tid = 0, t = 0, D = 512;
@SS@
    return ss;
}
int main() {
    float kv[512]{};
    uint32_t state = 1214;
    auto value = [&] {
        state = 1664525u * state + 1013904223u;
        return float(state >> 8) * 0x1p-22f - 2.f;
    };
    int differing = 0;
    for (int i = 0; i < 8192; ++i) {
        const float x = kv[0] = value(), y = kv[256] = value();
        const float ref = std::fma(y, y, x * x);
        differing += ref != std::fma(x, x, y * y);
        assert(run(kv) == ref);
    }
    assert(differing > 0);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'order'
            subprocess.run([CXX, '-std=c++17', '-O3', '-ffp-contract=off', '-x', 'c++', '-', '-o', str(binary)],
                           input=code.replace('@SS@', body), text=True, check=True, timeout=30)
            subprocess.run([binary], check=True, timeout=5, cwd=tmp)

    def test_device_replay(self):
        probe.host_test()

    def test_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'dispatch'
            for flags in [[], ['-DSTRATA_USE_HIP', '-DSTRATA_EXPERIMENTAL_GFX906']]:
                with self.subTest(flags=flags):
                    subprocess.run([CXX, '-std=c++17', *flags, '-x', 'c++', '-', '-o', str(binary)],
                                   input=dispatch(), text=True, check=True, timeout=30)
                    subprocess.run([binary], check=True, timeout=5, cwd=tmp)


if __name__ == '__main__':
    unittest.main()
