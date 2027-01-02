#!/usr/bin/env python3
"""Exercise the long-context scratch layout and actual projection loop without a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get("CXX", "c++")
SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def harness():
    model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")

    def part(start, end):
        begin = model.index(start)
        return model[begin:model.index(end, begin)]

    # Keep the original slab loop and GEMM call site. Scoring and top-k
    # happen after each projection and do not participate in this mock.
    return (TEST.replace("@GEMM@", part("    bool gemm(Dev&", "    // ---- the busy experts"))
            .replace("@LOOP@", part("const IndexSlab slab = index_slab(", "const int64_t pa ="))
            .replace("@PROJECT@", part("if (!gemm(d, c, l.i_wq_b, c.qr16", "Finish fi;")))


TEST = r"""
#include "ds4_index_slab.hpp"
#include "ds4_fat17.hpp"
#include <array>
#include <cassert>
#include <climits>
#include <string>
#include <tuple>
#include <vector>
using namespace strata::ds4;

struct Dev { int st = 37; };
struct Chunk {
    Fat17Gemm fat17;
    int C = 3072, A = 768, AI = 32, HQ = 32768, blas = 13;
    float *q, *o, *iq, *scores, *bm;
    uint16_t *qr16, *w16;
    size_t w16_elems = 8u << 20;
};

void storage() {
    // Pointers are only compared. No large device allocation is needed.
    float data[5]{};
    Chunk c{};
    c.q = data; c.o = data+1; c.iq = data+2; c.scores = data+3; c.bm = data+4;
    auto fallback = [&](IndexSlab x, long long pitch = 262208) {
        assert(x.rows == c.AI && x.pitch == pitch);
        assert(x.query == c.iq && x.score == c.scores && x.blocks == c.bm);
    };
    auto choose = [&](int n = 768, int64_t pos = 131072, int64_t ctx = 262144,
                      int ratio = 2, int heads = 32, int dim = 128, bool wide = true) {
        return index_slab(c, wide, n, ctx, pos, ratio, heads, dim, false, false, 2048, 8, 32840);
    };
    fallback(choose(768, 131072, 262144, 2, 32, 128, false));
    for (int n : {INT_MIN, -1, 0, 1, 31, 32, INT_MAX}) fallback(choose(n));
    for (int64_t p : {INT64_MIN, int64_t(-1), int64_t(32767), int64_t(262144-767), INT64_MAX})
        fallback(choose(768, p));
    fallback(choose(768, 32768, 262145), 262209);
    fallback(choose(768, 32768, INT64_MAX-64), INT64_MAX);
    for (int64_t ctx : {INT64_MIN, int64_t(-1), int64_t(0), INT64_MAX-63, INT64_MAX})
        fallback(choose(768, 32768, ctx), 0);
    for (int ratio : {-1, 0, 3, 4}) fallback(choose(768, 32768, 262144, ratio));
    fallback(choose(768, 32768, 262144, 2, 16));
    fallback(choose(768, 32768, 262144, 2, 32, 64));
    for (int ai : {0, 16, 64, 96, 128}) { c.AI = ai; fallback(choose()); }
    c.AI = 32;
    for (int n : {-1, 0}) {
        c.A = n; fallback(choose()); c.A = 768;
        c.HQ = n; fallback(choose()); c.HQ = 32768;
    }
    auto candidates = [&](int64_t start, int blocks, int block, bool source = false) {
        return index_slab(c, true, 768, 262144, start, 2, 32, 128, true, source, blocks, block, 32840);
    };
    fallback(candidates(131072, 2048, 8, true));
    for (int b : {INT_MIN, -1, 0, INT_MAX}) {
        fallback(candidates(131072, b, 8));
        fallback(candidates(131072, 2048, b));
        fallback(candidates(131072, b, b));
    }
    // Equal to or straddling a candidate threshold: preserve the old loop.
    for (int p : {65535, 65536, 65537}) fallback(candidates(p, 4096, 8));
    assert(candidates(65538, 4096, 8).pitch == 32768);
    for (size_t stride : {size_t(0), SIZE_MAX})
        fallback(index_slab(c, true, 768, 262144, 131072, 2, 32, 128, false, true, 2048, 8, stride));

    // Independently enumerate feasible groups instead of duplicating the
    // production integer divisions. Check all three backing allocations.
    for (int a : {1, 63, 64, 127, 256, 511, 768, 1024, INT_MAX})
    for (int hq : {4096, 16384, 32768, 65536, INT_MAX})
    for (int ctx : {65536, 131072, 196608, 262144})
    for (int n : {33, 63, 64, 65, 127, 256, 257, 639, 768})
    for (int start : {32768, 32769, 32770, ctx/2, ctx-n-1, ctx-n})
    for (int ratio : {1, 2})
    for (int mode : {0, 1, 2}) {
        c.A = a; c.HQ = hq;
        const bool source = mode == 1, shortlist = mode == 2;
        const size_t stride = (ctx+64)/8 + 64;
        const auto x = index_slab(c, true, n, ctx, start, ratio, 32, 128,
                                  shortlist, source, 2048, 8, stride);
        if (shortlist && start/ratio <= 16384) { fallback(x, ctx+64); continue; }
        const size_t keys = shortlist ? 16384 : (start+n)/ratio;
        const size_t pitch = 64*((keys+63)/64), words = size_t(a)*hq;
        int expected = 32;
        for (size_t r = 64; r <= 256; r += 32)
            if (r*pitch <= words && r*4096 <= words && (!source || r*stride <= size_t(c.AI)*(ctx+64)))
                expected = (int)r;
        if (expected == 32) { fallback(x, ctx+64); continue; }
        assert(x.rows == expected && x.pitch == (long long)pitch);
        assert(x.score == c.q && x.query == c.o && x.blocks == c.scores);
        assert(size_t(x.rows)*x.pitch <= words && size_t(x.rows)*4096 <= words);
        if (source) assert(size_t(x.rows)*stride <= size_t(c.AI)*(ctx+64));
    }
}

// Each operation identifies a rectangle in the output, the corresponding
// input range and its weight tile. The stubs never multiply or dereference.
using Call = std::tuple<int, int, int, int, int, int, int, float>;
struct Trace {
    const uint16_t *x, *weights;
    float* y;
    int col, width, k, fail_at, pf_calls;
    bool pf_success;
    std::vector<std::pair<int,int>> decoded;
    std::vector<Call> calls;
} trace;

namespace x3 {
struct Mat { int n, k, fmt, col = 0; };
Mat view(Mat m, int c, int n) {
    assert(c >= 0 && c+n <= m.n && c%128 == 0);
    m.col = c; m.n = n; return m;
}
void decode(Mat m, uint16_t* w, bool trans, int st) {
    assert(st == 37 && !trans && w == trace.weights);
    trace.col = m.col; trace.width = m.n; trace.k = m.k;
    trace.decoded.emplace_back(m.col, m.n);
}
void reconstruct_rows(Mat m, uint16_t* w, bool trans, int st) {
    assert(m.fmt == 0); decode(m, w, trans, st);
}
}
namespace gg {
x3::Mat view(x3::Mat m, int c, int n) { assert(m.fmt); return x3::view(m, c, n); }
void rows(x3::Mat m, uint16_t* w, bool trans, int st) {
    assert(m.fmt); x3::decode(m, w, trans, st);
}
}

using cublasStatus_t = int;
enum { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_OP_T, CUBLAS_OP_N, CUDA_R_16F, CUDA_R_32F,
       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP };
int cublasGemmEx(int handle, int ta, int tb, int nc, int nr, int k, const float* alpha,
                 const uint16_t* w, int wt, int ldw, const uint16_t* input, int xt, int ldx,
                 const float* beta, float* output, int yt, int ldy, int compute, int algo) {
    assert(handle == 13 && ta == CUBLAS_OP_T && tb == CUBLAS_OP_N && *alpha == 1);
    assert(w == trace.weights && k == trace.k && ldw == k && nc == trace.width);
    assert(wt == CUDA_R_16F && xt == CUDA_R_16F && yt == CUDA_R_32F);
    assert(compute == CUBLAS_COMPUTE_32F && algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    trace.calls.emplace_back(trace.col, nc, nr, input-trace.x, output-trace.y, ldx, ldy, *beta);
    return (int)trace.calls.size() == trace.fail_at ? 7 : CUBLAS_STATUS_SUCCESS;
}
namespace strata::ds4 {
bool dense_pfgemm_default(int, bool) { return true; }
}
int env_tri(const char*) { return 1; }
bool defaults_026() { return true; }
bool strata_pf_gemm_f16_ld(const uint16_t*, int, const uint16_t*, int, float*, int nr, int,
                           int, int, float, int st) {
    assert(st == 37 && nr >= 64);
    ++trace.pf_calls;
    return trace.pf_success;
}

struct Impl {
@GEMM@
    size_t bm_stride() const { return 32840; }
    bool project(Dev& d, Chunk& c, int T, int64_t p0, int R, bool wide, bool source, bool shortlist,
                 x3::Mat m, std::string& err) {
        struct { int max_context = 262144; } o;
        struct { int ix_heads, ix_hd, cand_topk, cand_blk, q_lora; } g{32,128,2048,8,m.k};
        struct { bool uses_cand, cand_src; x3::Mat i_wq_b; } l{shortlist,source,m};
        @LOOP@
            @PROJECT@
        }
        return true;
    }
};

void projections() {
    Impl impl;
    Dev d;
    Chunk c{};
    std::string err;
    alignas(16) static std::array<uint16_t,770*1536> x{};
    std::vector<float> q(256*4096), scratch(128*4096);
    uint16_t weight{};
    c.w16 = &weight; c.qr16 = x.data(); c.o = q.data(); c.iq = scratch.data();
    const x3::Mat m{4096,1536,1};
    for (bool wide : {false,true})
    for (int mode : {0,1,2})
    for (int rows : {1,31,32,33,64,127,224,255,256,257,639,767,768}) {
        const bool source = mode == 1, shortlist = mode == 2;
        const auto slab = index_slab(c, wide, rows, 262144, 131072, 2, 32, 128,
                                     shortlist, source, 2048, 8, impl.bm_stride());
        trace = {x.data(), &weight, slab.query};
        assert(impl.project(d,c,rows,131072,2,wide,source,shortlist,m,err));
        assert(trace.pf_calls == 0);
        assert(trace.decoded.size() == size_t((rows+slab.rows-1)/slab.rows));
        assert(trace.calls.size() == size_t((rows+31)/32));
        for (int r = 0; r < rows; r += 32)
            assert(trace.calls[r/32] == Call(0,4096,std::min(32,rows-r),r*1536,
                                            (r%slab.rows)*4096,1536,4096,0.0f));
    }

    // Other context budgets can have a larger original projection size.
    // A wide override must leave its shape and optional fast path intact.
    c.AI = 96;
    trace = {x.data(), &weight, scratch.data()};
    assert(impl.project(d,c,193,65536,2,true,false,false,m,err));
    assert(trace.calls.size() == 3 && trace.decoded.size() == 3);
    for (int r = 0; r < 193; r += 96)
        assert(trace.calls[r/96] == Call(0,4096,std::min(96,193-r),r*1536,0,1536,4096,0.0f));
#if defined(STRATA_USE_HIP)
    assert(trace.pf_calls == 2);
#endif
    c.AI = 32;

    // Padded strides, nonzero beta and a partial final column tile. Compare
    // with an independent series of ordinary calls for the same 32-row groups.
    constexpr int ldx = 137, ldy = 797, rows = 107;
    c.w16_elems = 300*127;
    for (int fmt : {0,1}) {
        const x3::Mat t{777,127,fmt};
        trace = {x.data(), &weight, q.data()};
        for (int r = 0; r < rows; r += 32)
            assert(impl.gemm(d,c,t,x.data()+r*ldx,ldx,std::min(32,rows-r),q.data()+r*ldy,ldy,0.5f,err));
        auto reference = trace.calls;
        assert(reference.size() == 16 && trace.decoded.size() == 16);
        trace = {x.data(), &weight, q.data()};
        assert(impl.gemm(d,c,t,x.data(),ldx,rows,q.data(),ldy,0.5f,err,32));
        const std::vector<std::pair<int,int>> tiles{{0,256},{256,256},{512,256},{768,9}};
        assert(trace.decoded == tiles && trace.calls.size() == 16 && !trace.pf_calls);
        for (int tile = 0; tile < 4; ++tile)
            for (int group = 0; group < 4; ++group)
                assert(trace.calls[tile*4 + group] == reference[group*4 + tile]);
        trace = {x.data(), &weight, q.data()};
        trace.fail_at = 2;
        assert(!impl.gemm(d,c,t,x.data(),ldx,rows,q.data(),ldy,0.5f,err,32));
        assert(err == "cublasGemmEx: status 7" && trace.calls.size() == 2 && trace.decoded.size() == 1);
    }
    trace = {x.data(), &weight, q.data()};
    for (int n : {-1,0}) assert(impl.gemm(d,c,m,nullptr,0,n,nullptr,0,0,err,32));
    assert(trace.calls.empty() && trace.decoded.empty());
    // A non-index caller keeps its original, ungrouped fast path.
    c.w16_elems = 8u << 20;
    trace.pf_success = true;
    assert(impl.gemm(d,c,m,x.data(),1536,128,q.data(),4096,0,err));
#if defined(STRATA_USE_HIP)
    assert(trace.pf_calls == 1 && trace.calls.empty());
#else
    assert(trace.pf_calls == 0 && trace.calls.size() == 1 && std::get<2>(trace.calls[0]) == 128);
#endif
}

int main() { storage(); projections(); }
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class IndexSlabTest(unittest.TestCase):
    def test_storage_and_projection(self):
        flags = ["-std=c++17", "-O1", "-I", str(SRC)]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="strata-index-slab-") as tmp:
            binary = Path(tmp) / "index-slab"
            for hip in (False, True):
                with self.subTest(hip=hip):
                    define = ["-DSTRATA_USE_HIP"] if hip else []
                    subprocess.run([CXX, *flags, *define, "-x", "c++", "-", "-o", str(binary)],
                                   input=harness(), text=True, check=True)
                    subprocess.run([str(binary)], cwd=tmp, timeout=15, check=True)


if __name__ == "__main__":
    unittest.main()
