#!/usr/bin/env python3
"""Host parity, batching, aliasing and IQ4_NL row maps for EGEMM17 and EGUNIQUE17.

CXX=g++ UBSAN=1 python3 tools/test_mi50_egemm17.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_egemm17.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine/src/dsv41_mi50"
CXX = os.environ.get("CXX", "c++")
MODEL = (SRC / "ds4_model.cu").read_text(encoding="utf-8")


def section(first, after):
    a = MODEL.index(first)
    return MODEL[a:MODEL.index(after, a)]


def harness():
    # Use the actual production gemm() and the actual layer_chunk Engram loop.
    fat = (SRC / "ds4_fat17.hpp").read_text(encoding="utf-8")
    fuse = (fat[fat.index("    static bool measured_tail("):fat.index("    bool query(")] +
            fat[fat.index("    bool fuse_engram("):fat.index("    bool latent(")])
    return (TEST.replace("@FUSE@", fuse).replace("@GEMM@", section("    bool gemm(Dev& d, Chunk& c,", "    // ---- the busy experts"))
            .replace("@BLOCK@", section("        // Engram, in slabs of 256 tokens", "        prof_mark(d, 4);")))


TEST = r"""
#include "ds4_egemm17.hpp"
#include "ds4_egunique17.hpp"
#include <random>
#include "ds4_fat17.hpp"
#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
using std::size_t;
// Exercise gemm()'s actual full and partial slab dispatch without linking ROCm.
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
#define STRATA_ROCBLAS_AVAILABLE 1
#endif
using hipStream_t = int;
bool coalesce = false, dense_tails = false;
struct FatMock : strata::ds4::Fat17Gemm {
    int stream = 0, engram = 0, engram_refused = 0, eg_tail = 0;
    bool enabled = true, dense2 = false, dense3 = false;
    bool product(int id, int m, int n, int k, const uint16_t* w, const uint16_t* x, float* y, int ldy);
@FUSE@
    template<class... A> bool latent(A...) { assert(false); return false; }
};
using strata::ds4::Engram17View;

constexpr int kH = 4, kD = 5120, kCols = 24, kEhd = 256;
constexpr int kWidth = kCols * kEhd, kOut = (kH + 1) * kD;
constexpr int kMaxC = 3072;
constexpr int kSel[2] = {0, kD - 1};

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs = x & 0x7fffffffu;
    if (abs >= 0x47800000u) return (uint16_t) (sign | 0x7c00u);
    if (abs < 0x38800000u) return (uint16_t) sign;
    const int e = (int) ((abs >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = abs & 0x7fffffu;
    return (uint16_t) (sign | ((uint32_t) e << 10) | ((mant + 0x1000u) >> 13));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            u = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Projection {
    enum Failure { None, Copy, Event, Gemm };
    Failure failure = None;
    const uint8_t* host = nullptr;
    uint8_t* device = nullptr;
    float* hidden = nullptr;
    std::vector<uint8_t> expected;
    std::vector<int> visits, batches;
    int projected = 0, inputs = 0, gated = 0, copies = 0, events = 0;
} proj;
constexpr size_t kPer = kCols * (kEhd + kEhd / 32);
int index17(const uint8_t* src, int t, int which) {
    uint16_t value;
    std::memcpy(&value, src + (t+1)*kPer - 4 + 2*which, sizeof(value));
    return value;
}

struct Ev {
    char op;   // 'r' reconstruct, 'g' default BLAS, 'i' indexed BLAS
    int kind;  // 0 old buffers, 1 c.o views, -1 reconstruct
    int col, nc, nr, k, ldx, ldy, in_row, out_row;
    float beta;
};

bool operator==(const Ev& a, const Ev& b) {
    return a.op == b.op && a.kind == b.kind && a.col == b.col && a.nc == b.nc && a.nr == b.nr &&
           a.k == b.k && a.ldx == b.ldx && a.ldy == b.ldy && a.in_row == b.in_row &&
           a.out_row == b.out_row && a.beta == b.beta;
}

struct Trace {
    int reconstructs = 0, pf_calls = 0;
    uint16_t* w16 = nullptr;
    int st = 0;
    int last_col = 0, last_nc = 0, last_k = 0;
    uint64_t x_base[2] = {0, 0};
    uint64_t y_base[2] = {0, 0};
    bool pf_success = false;
    std::vector<Ev> evs;
} trace;

namespace x3 {
struct Mat {
    int n = 0, k = 0, fmt = 0, col = 0;
};
inline Mat view(Mat m, int c, int n) {
    assert(c >= 0 && n > 0 && c + n <= m.n && c % 128 == 0);
    m.col = c;
    m.n = n;
    return m;
}
void rows_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, int st);
void reconstruct_rows(const Mat& m, uint16_t* dst, bool bf16, int st);
}  // namespace x3

void note_reconstruct(const x3::Mat& m, uint16_t* dst, int st);

namespace x3 {
void reconstruct_rows(const Mat& m, uint16_t* dst, bool bf16, int st) {
    assert(!bf16);
    note_reconstruct(m, dst, st);
}
}  // namespace x3

namespace gg {
inline x3::Mat view(x3::Mat m, int c, int n) {
    assert(m.fmt != 0);
    return x3::view(m, c, n);
}
inline void rows(x3::Mat m, uint16_t* dst, bool trans, int st) {
    assert(m.fmt != 0 && !trans);
    note_reconstruct(m, dst, st);
}
}  // namespace gg

void note_reconstruct(const x3::Mat& m, uint16_t* dst, int st) {
    assert(dst == trace.w16 && st == trace.st && m.k == kWidth);
    assert(m.col >= 0 && m.n > 0 && m.col + m.n <= kOut && m.col % 128 == 0 && m.n % 128 == 0);
    ++trace.reconstructs;
    trace.last_col = m.col;
    trace.last_nc = m.n;
    trace.last_k = m.k;
    dst[0] = (uint16_t) (m.col ^ m.n);
    trace.evs.push_back(Ev{'r', -1, m.col, m.n, 0, m.k, 0, 0, 0, 0, 0.0f});
}

using cublasStatus_t = int;
enum {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_OP_T,
    CUBLAS_OP_N,
    CUDA_R_16F,
    CUDA_R_32F,
    CUBLAS_COMPUTE_32F,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP
};

int cublasGemmEx(int handle, int ta, int tb, int nc, int nr, int k, const float* alpha,
                 const uint16_t* w, int wt, int ldw, const uint16_t* input, int xt, int ldx,
                 const float* beta, float* output, int yt, int ldy, int compute, int algo) {
    assert(handle == 13 && ta == CUBLAS_OP_T && tb == CUBLAS_OP_N && *alpha == 1.0f);
    assert(w == trace.w16 && wt == CUDA_R_16F && xt == CUDA_R_16F && yt == CUDA_R_32F);
    assert(ldw == k && k == trace.last_k && k == kWidth);
    assert(nc == trace.last_nc && nc > 0 && nc % 128 == 0 && trace.last_col + nc <= kOut);
    assert(ldx == kWidth && ldy == kOut && nr > 0 && (nr <= 256 || (coalesce && nr == 768) ||
                                                   (dense_tails && nr < 768)));
    assert(compute == CUBLAS_COMPUTE_32F && algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    assert(trace.st == 0 && *beta == 0.0f);
    const uint64_t op = (uint64_t) (uintptr_t) output;
    int kind = -1, out_row = -1;
    for (int kd = 0; kd < 2; ++kd) {
        const uint64_t base = trace.y_base[kd];
        const size_t rows = kd == 0 ? 256 : 768;
        if (op < base) continue;
        const uint64_t diff = op - base;
        if (diff % sizeof(float) != 0) continue;
        const uint64_t elems = diff / sizeof(float);
        if (elems >= (uint64_t) rows * (uint64_t) ldy) continue;
        if (elems % (uint64_t) ldy != (uint64_t) trace.last_col) continue;
        kind = kd;
        out_row = (int) (elems / (uint64_t) ldy);
        break;
    }
    assert(kind >= 0);
    const uint64_t ip = (uint64_t) (uintptr_t) input;
    assert(ip >= trace.x_base[kind]);
    const uint64_t idiff = ip - trace.x_base[kind];
    assert(idiff % sizeof(uint16_t) == 0);
    const uint64_t ielem = idiff / sizeof(uint16_t);
    assert(ielem % (uint64_t) ldx == 0);
    const int in_row = (int) (ielem / (uint64_t) ldx);
    assert(in_row >= 0 && in_row <= 512 && in_row + nr <= 768);
    trace.evs.push_back(Ev{'g', kind, trace.last_col, nc, nr, k, ldx, ldy, in_row, out_row, *beta});
    if (proj.failure == Projection::Gemm) return 7;
    // Only the columns engram_gate reads are computed; every row is written.
    for (int r = 0; r < nr; ++r) {
        const uint16_t* in = input + (size_t) r * (size_t) ldx;
        float* out = output + (size_t) r * (size_t) ldy;
        for (int kk = 0; kk <= kH; ++kk)
            for (int sel = 0; sel < 2; ++sel) {
                const int gcol = kk * kD + kSel[sel];
                if (gcol < trace.last_col || gcol >= trace.last_col + nc) continue;
                const int sample = (int) (((uint64_t) gcol * 17u + 123u) % (uint64_t) k);
                const float v = f16_to_f32(in[sample]);
                out[gcol - trace.last_col] = v * 2.0f + (float) ((gcol * 3 + 7) % 97) * 0.25f;
            }
    }
    return CUBLAS_STATUS_SUCCESS;
}

bool FatMock::product(int id, int m, int n, int k, const uint16_t* w, const uint16_t* x, float* y, int ldy) {
    assert(dense3 && id == -605559679 && m == 1280 && n == 256 && k == kWidth && ldy == kOut);
    const float one = 1.f, zero = 0.f;
    const int rc = cublasGemmEx(13, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, w, CUDA_R_16F, k,
                                x, CUDA_R_16F, k, &zero, y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    trace.evs.back().op = 'i';
    return rc == CUBLAS_STATUS_SUCCESS;
}

namespace strata::ds4 {
inline bool dense_pfgemm_default(int, bool) { return true; }
}  // namespace strata::ds4
int env_tri(const char*) { return 1; }
bool defaults_026() { return true; }
bool strata_pf_gemm_f16_ld(const uint16_t* x, int ldx, const uint16_t* w, int k, float* y, int nr, int nc,
                           int ldw, int ldy, float beta, int st) {
    (void) x; (void) ldx; (void) w; (void) k; (void) y; (void) nc; (void) ldw; (void) ldy; (void) beta;
    assert(st == 0 && nr >= 64);
    ++trace.pf_calls;
    return trace.pf_success;
}

namespace x3 {
void rows_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, int st) {
    assert(idx == nullptr && ldx == kWidth && ncols == kWidth && nrows > 0 && nrows <= 256 && st == 0);
    for (int r = 0; r < nrows; ++r)
        for (int c = 0; c < ncols; ++c)
            out[(size_t) r * (size_t) ncols + (size_t) c] =
                f32_to_f16(x[(size_t) r * (size_t) ldx + (size_t) c]);
}
}  // namespace x3

void engram_dequant_tok(const uint8_t* src, size_t per, int cols, int T, int hd, float* out, int st, int fmt) {
    (void) st;
    assert(cols == kCols && hd == kEhd && T > 0 && T <= 256);
    assert(per == (size_t) kCols * (size_t) (kEhd + kEhd / 32));
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < cols; ++c)
            for (int e = 0; e < hd; ++e)
                out[((size_t) t * (size_t) cols + (size_t) c) * (size_t) hd + (size_t) e] =
                    (float) src[(size_t) t * per + (size_t) c * (size_t) hd + (size_t) (fmt == 2 ? e % 144 : e)] * 0.5f + 1.0f;
}

std::vector<int> gate_sizes;
void engram_gate(float* h, const float* kv, const float* w, int hc, int dim, int T, float eps, int st) {
    (void) w; (void) eps; (void) st;
    assert(hc == kH && dim == kD && T > 0);
    gate_sizes.push_back(T);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < hc; ++k) {
            float* hk = h + ((size_t) t * (size_t) hc + (size_t) k) * (size_t) dim;
            const float* row = kv + (size_t) t * (size_t) (hc + 1) * (size_t) dim;
            const float* key = row + (size_t) k * (size_t) dim;
            const float* val = row + (size_t) hc * (size_t) dim;
            for (int sel = 0; sel < 2; ++sel) {
                const int e = kSel[sel];
                hk[e] = hk[e] + key[e] * 0.5f + val[e] * 0.25f + (float) k * 0.125f;
            }
        }
}

// Read the device maps, never the oracle, to emulate gather and scatter.
// Match the same sampled columns and token-specific gate as the reference.
void eg_input17(const uint8_t* src, int first, int count, uint16_t* out, int st) {
    assert(src == proj.device && proj.events == 1 && st == 0);
    assert(first == proj.inputs && first == proj.gated && first < proj.projected);
    assert(count == std::min(768, proj.projected-first) && count % 256 == 0);
    assert((uintptr_t) out == trace.x_base[1]);
    for (int i = 0; i < count; ++i) {
        const int from = index17(src, first+i, 1);
        assert(from < (int)proj.visits.size());
        for (int j = 0; j < kWidth; ++j) {
            const size_t off = from*kPer + (j/256)*256 + (j%256)%144;
            out[i*kWidth+j] = f32_to_f16(src[off] * 0.5f + 1.0f);
        }
    }
    proj.inputs += count;
}

void eg_gate17(float* h, const float* kv, const float* w, int T, float eps, const uint8_t* src,
               int first, int count, int st) {
    assert(src == proj.device && h == proj.hidden && (uintptr_t)kv == trace.y_base[1]);
    assert(T == (int)proj.visits.size() && st == 0 && first == proj.gated && first+count == proj.inputs);
    proj.batches.push_back(count);
    proj.gated += count;
    for (int t = 0; t < T; ++t) {
        const int id = index17(src,t,0);
        if (id < first || id >= first+count) continue;
        assert(++proj.visits[t] == 1);
        engram_gate(h + (size_t)t*kH*kD, kv + (size_t)(id-first)*kOut, w, kH, kD, 1, eps, st);
    }
}

struct Dev {
    int st = 0;
    int id = 0;
};
struct Chunk {
    FatMock fat17;
    uint16_t *x16 = nullptr, *qr16 = nullptr;
    float *qr = nullptr, *kvr = nullptr, *q = nullptr;
    int C = kMaxC;
    int A = 768;
    int HQ = 32768;
    size_t w16_elems = (size_t) 8u << 20;
    uint8_t* eg_rows = nullptr;
    float *eg_x = nullptr, *eg_kv = nullptr, *o = nullptr, *h = nullptr;
    uint16_t *eg_x16 = nullptr, *w16 = nullptr;
    uint8_t* eg_host[2] = {nullptr, nullptr};
    int eg_ev[2] = {10, 11};
    int blas = 13;
};
struct Pk {
    bool gguf = true;
    int eg_ngram = 4;
    int eg_heads = 8;
    int eg_hd = 256;
};
struct G {
    int hc = kH;
    int dim = kD;
    float eps = 1e-6f;
};
struct Layer {
    int eg = 0, il = 0;
    x3::Mat eg_wkv;
    float* eg_w = nullptr;
};
struct Wp {
    int eg_slot = -1;
    int k = 0;
};
enum { cudaSuccess = 0, cudaMemcpyHostToDevice = 3 };
int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, int st) {
    assert(kind == cudaMemcpyHostToDevice && st == 0);
    if (proj.host) {
        assert(src == proj.host && dst == proj.device && bytes == proj.expected.size());
        assert(++proj.copies == 1 && !proj.events);
        assert(!std::memcmp(src,proj.expected.data(),bytes));
        if (proj.failure == Projection::Copy) return 8;
    }
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}
int cudaEventRecord(int ev, int st) {
    if (proj.host) {
        assert(ev == 11 && proj.copies == 1 && ++proj.events == 1);
        assert(!std::memcmp(proj.device,proj.expected.data(),proj.expected.size()));
        if (proj.failure == Projection::Event) return 9;
    }
    assert(st == 0);
    return cudaSuccess;
}
#define CK(x) do { if ((x) != cudaSuccess) { assert(proj.failure != Projection::None); return false; } } while (0)

uint8_t byte_at(size_t i) {
    uint64_t x = (uint64_t) i * 2654435761ull + 0x9e3779b97f4a7c15ull;
    x ^= x >> 29;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 32;
    return (uint8_t) (x >> 56);
}

struct Model {
    Dev d;
    Chunk c;
    Pk pk;
    G g;
    Layer l;
    struct { bool expert_cache = false; } o;
    bool eg_compact = false;
    int yoco = -1;
    int yoco_layer() const { return yoco; }
    std::vector<uint8_t> eg_fmt{0, 1};
    std::vector<std::unique_ptr<uint8_t[]>> blocks;
    uint8_t* host[2] = {nullptr, nullptr};

    template <class T>
    T* alloc(size_t bytes) {
        auto p = std::unique_ptr<uint8_t[]>(new uint8_t[bytes]);
        T* r = reinterpret_cast<T*>(p.get());
        blocks.push_back(std::move(p));
        return r;
    }
    Model() {
        l.eg_wkv.n = kOut;
        l.eg_wkv.k = kWidth;
        l.eg_wkv.fmt = 1;
        c.eg_rows = alloc<uint8_t>((size_t) c.C * kCols * (kEhd + kEhd / 32));
        c.eg_x = alloc<float>((size_t) 256 * kWidth * sizeof(float));
        c.eg_x16 = alloc<uint16_t>((size_t) 256 * kWidth * sizeof(uint16_t));
        c.eg_kv = alloc<float>((size_t) 256 * kOut * sizeof(float));
        c.o = alloc<float>((size_t) c.A * (size_t) c.HQ * sizeof(float));
        c.w16 = alloc<uint16_t>(c.w16_elems * sizeof(uint16_t));
        c.h = alloc<float>((size_t) kMaxC * kH * kD * sizeof(float));
        const size_t host_bytes = (size_t) c.C * 2 * kCols * (kEhd + kEhd / 32);
        for (int sl = 0; sl < 2; ++sl) {
            host[sl] = alloc<uint8_t>(host_bytes);
            c.eg_host[sl] = host[sl];
            for (size_t i = 0; i < host_bytes; ++i) host[sl][i] = byte_at(i + (size_t) sl * 17u);
        }
        l.eg_w = alloc<float>((size_t) kH * kD * sizeof(float));
    }

    void init_h(int T) {
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < kH; ++k) {
                float* hk = c.h + ((size_t) t * kH + k) * kD;
                for (int sel = 0; sel < 2; ++sel) {
                    const int e = kSel[sel];
                    hk[e] = (float) (((t * 131 + k * 17 + e * 3) % 251)) * 0.5f + 0.25f;
                }
            }
    }
    std::vector<float> get_h(int T) const {
        std::vector<float> v;
        v.reserve((size_t) T * kH * 2);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < kH; ++k) {
                const float* hk = c.h + ((size_t) t * kH + k) * kD;
                for (int sel = 0; sel < 2; ++sel) v.push_back(hk[kSel[sel]]);
            }
        return v;
    }
    bool run(int T, int eg = 0, int eg_slot = -1, int wp_k = 0, int fmt = 1) {
        l.eg = eg;
        l.eg_wkv.fmt = fmt;
        std::memset(c.eg_rows, 0, (size_t) T * kCols * (kEhd + kEhd / 32));
        trace = Trace{};
        trace.w16 = c.w16;
        trace.st = 0;
        trace.x_base[0] = (uint64_t) (uintptr_t) c.eg_x16;
        trace.y_base[0] = (uint64_t) (uintptr_t) c.eg_kv;
        trace.x_base[1] = (uint64_t) (uintptr_t) reinterpret_cast<uint16_t*>(c.o);
        trace.y_base[1] = (uint64_t) (uintptr_t) (reinterpret_cast<uint8_t*>(c.o) +
                                                   (size_t) 768 * kWidth * sizeof(uint16_t));
        gate_sizes.clear();
        c.fat17.dense2 = coalesce;
        c.fat17.dense3 = dense_tails;
        const int H = kH;
        const int D = kD;
        Wp wp;
        wp.eg_slot = eg_slot;
        wp.k = wp_k;
        const int s = 0;
        std::string err;
@BLOCK@
        assert(err.empty());
        return true;
    }
@GEMM@
};

std::vector<Ev> expected_events(int T, bool batched) {
    std::vector<Ev> out;
    if (!batched) {
        for (int b = 0; b < T; b += 256) {
            const int ns = std::min(256, T - b);
            for (int tile = 0; tile < kOut / 1280; ++tile) {
                const int col = tile * 1280;
                out.push_back(Ev{'r', -1, col, 1280, 0, kWidth, 0, 0, 0, 0, 0.0f});
                out.push_back(Ev{'g', 0, col, 1280, ns, kWidth, kWidth, kOut, 0, 0, 0.0f});
            }
        }
    } else {
        for (int b = 0; b < T; b += 768) {
            const int ns = std::min(768, T - b);
            for (int tile = 0; tile < kOut / 1280; ++tile) {
                const int col = tile * 1280;
                out.push_back(Ev{'r', -1, col, 1280, 0, kWidth, 0, 0, 0, 0, 0.0f});
                int step = coalesce && ns == 768 ? 768 : 256;
                if (dense_tails) {
                    switch (ns) {
                        case 512: case 673: case 675: step = 512; break;
                        case 706: case 710: case 731: case 741: case 743: case 745: step = ns; break;
                    }
                }
                const char op = dense_tails && ns == 256 ? 'i' : 'g';
                for (int r = 0; r < ns; r += step)
                    out.push_back(Ev{op, 1, col, 1280, std::min(step, ns - r), kWidth, kWidth, kOut, r, r, 0.0f});
            }
        }
    }
    return out;
}

std::vector<int> expected_gate(int T, bool batched) {
    std::vector<int> out;
    const int step = batched ? 768 : 256;
    for (int r = 0; r < T; r += step) out.push_back(std::min(step, T - r));
    return out;
}

bool same_events(const std::vector<Ev>& a, const std::vector<Ev>& b) {
    if (a != b) {
        std::fprintf(stderr, "event mismatch: got %zu expected %zu\n", a.size(), b.size());
        for (size_t i = 0; i < a.size() && i < b.size(); ++i)
            if (!(a[i] == b[i]))
                std::fprintf(stderr, "  %zu: got %c k%d col %d nc %d nr %d ldx %d ldy %d in %d out %d b %.1f\n",
                             i, a[i].op, a[i].kind, a[i].col, a[i].nc, a[i].nr, a[i].ldx, a[i].ldy,
                             a[i].in_row, a[i].out_row, a[i].beta);
    }
    return a == b;
}

#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
constexpr bool kGfx906 = true;
#else
constexpr bool kGfx906 = false;
#endif

void projected_parity() {
    Model m;
    auto test = [&](int T, int distinct, const char* mode, bool compact, int fmt, bool slab, int projected,
                    Projection::Failure error = Projection::None) {
        // Use the second layer and second slot. Shuffle repeated keys so that
        // a representative need not be at its projected row. Padding varies.
        uint8_t* host = m.host[1] + m.c.C*kPer;
        std::vector<int> keys(T), ids(distinct,-1), first, inverse;
        for (int t=0;t<T;++t) keys[t]=t%distinct;
        const bool prefix = mode && !std::strcmp(mode,"2");
        const int head = prefix ? T / 768 * 768 : T;
        std::shuffle(keys.begin(), keys.begin()+head, std::mt19937(13579));
        // Distinct tail payloads ensure any earlier start or gate spill is visible.
        if (prefix) {
            ids.resize(distinct + T-head, -1);
            for (int t=head; t<T; ++t) keys[t]=distinct+t-head;
        }
        for (int t=0;t<T;++t) {
            const int key = keys[t];
            auto* p = host + t*kPer;
            std::memset(p, 1+t%251, kPer);
            if (ids[key] == -1) {
                ids[key] = (int)first.size();
                first.push_back(t);
                for (int c=0;c<24;++c)
                    for (int j=0;j<144;++j) p[c*256+j]=byte_at((size_t)key*kPer+c*256+j);
            } else {
                for (int c=0;c<24;++c)
                    std::memcpy(p+c*256,host+first[ids[key]]*kPer+c*256,144);
            }
            inverse.push_back(ids[key]);
        }
        m.eg_fmt[1]=uint8_t(fmt);
        m.eg_compact=compact;
        setenv("DS4_MI50_EGEMM17", slab ? "1" : "0", 1);
        unsetenv("DS4_MI50_EGUNIQUE17");
        proj = Projection{};
        const std::vector<uint8_t> original(host, host+T*kPer);
        m.init_h(T);
        assert(m.run(T,1,1));
        assert(!std::memcmp(host,original.data(),original.size()));
        assert(same_events(trace.evs, expected_events(T,slab && kGfx906)));
        assert(gate_sizes == expected_gate(T,slab && kGfx906));
        const auto ref=m.get_h(T);
        if (mode) setenv("DS4_MI50_EGUNIQUE17",mode,1);
        if (!kGfx906) projected=0;
        proj.failure=error;
        proj.host=host;
        proj.device=m.c.eg_rows;
        proj.hidden=m.c.h;
        proj.visits.assign(projected ? head : T,0);
        proj.projected=projected;
        proj.expected=original;
        if (projected) {
            assert((int)first.size()==distinct+T-head && inverse != keys);
            for (int t=0;t<head;++t) {
                uint16_t map[2] = {uint16_t(inverse[t]),uint16_t(t < distinct ? first[t] : 0)};
                std::memcpy(proj.expected.data()+(t+1)*kPer-4, map, 4);
            }
        }
        m.init_h(T);
        const bool ok=m.run(T,1,1);
        assert(ok == (error==Projection::None));
        assert(proj.copies==1 && proj.events==(error==Projection::Copy ? 0 : 1));
        assert(!std::memcmp(host,proj.expected.data(),proj.expected.size()));
        if (!ok) {
            assert(proj.inputs == (projected && error==Projection::Gemm ? std::min(projected,768) : 0));
            assert(!proj.gated && gate_sizes.empty());
            assert(trace.evs.empty() == (error!=Projection::Gemm));
            return;
        }
        assert(proj.inputs==projected && proj.gated==projected);
        assert(same_events(trace.evs, expected_events(projected ? projected+T-head : T, slab && kGfx906)));
        if (projected) {
            assert(proj.batches == expected_gate(projected,true));
            assert(proj.visits == std::vector<int>(head,1));
            std::vector<int> gates(head,1);
            if (head < T) gates.push_back(T-head);
            assert(gate_sizes == gates);
        } else {
            assert(proj.batches.empty() && gate_sizes == expected_gate(T,slab && kGfx906));
        }
        assert(m.get_h(T) == ref);
    };
    for (const char* off : {"0", "", "01", "1x", "2"}) test(512,73,off,true,2,true,0);
    test(512,73,nullptr,true,2,true,0);
    test(512,73,"1",false,2,true,0);
    test(512,73,"1",true,0,true,0);
    test(512,73,"1",true,1,true,0);
    test(512,73,"1",true,2,false,0);
    m.yoco = 1;
    test(512,73,"1",true,2,true,0);
    m.yoco = -1;
    test(512,512,"1",true,2,true,0);
    test(768,513,"1",true,2,true,0);
    test(767,55,"1",true,2,true,0);
    test(512,73,"1",true,2,true,256);
    test(768,512,"1",true,2,true,512);
    test(3072,931,"1",true,2,true,1024);
    for (auto error : {Projection::Copy,Projection::Event,Projection::Gemm})
        test(512,73,"1",true,2,true,256,error);
    coalesce = kGfx906;
    test(3049,1536,"2",true,2,true,1536);
    test(3047,769,"2",true,2,true,1536);
    test(2979,768,"2",true,2,true,768);
    test(3035,37,"2",true,2,true,768);
    test(3072,2304,"2",true,2,true,2304);
    test(3072,2305,"2",true,2,true,0);
    test(3049,1537,"2",true,2,true,0);
    test(3049,700,"1",true,2,true,0);
    test(3049,700,"2x",true,2,true,0);
    test(2303,700,"2",true,2,true,0);
    test(2304,700,"2",false,2,true,0);
    test(2304,700,"2",true,1,true,0);
    test(2304,700,"2",true,2,false,0);
    m.yoco = 20;
    test(2304,700,"2",true,2,true,0);
    m.yoco = -1;
    m.pk.gguf = false;
    test(2304,700,"2",true,2,true,0);
    m.pk.gguf = true;
    m.o.expert_cache = true;
    test(2304,700,"2",true,2,true,0);
    m.o.expert_cache = false;
    if (kGfx906) {
        dense_tails = true;
        // Both the full and compacted prefixes retain the original tail.
        // In particular, 673/675 must end with an unchanged 161/163-row GEMM.
        for (int tail : {256,512,673,674,675,706,710,731,741,743,745}) {
            const int before = m.c.fat17.eg_tail;
            test(2304+tail,769,"2",true,2,true,1536);
            assert(m.c.fat17.eg_tail-before == (tail==674 ? 0 : 2*20));
        }
        dense_tails = false;
    }
    coalesce = false;
    test(3049,769,"2",true,2,true,1536);
    for (auto error : {Projection::Copy,Projection::Event,Projection::Gemm})
        test(3035,769,"2",true,2,true,1536,error);
    proj=Projection{};
    unsetenv("DS4_MI50_EGUNIQUE17");
}

void parity_tails() {
    Model m;
    const int rows[] = {1, 17, 255, 256, 257, 767, 768, 769, 1536, 3049};
    int old_last = 0, new_last = 0;
    for (int T : rows) {
        setenv("DS4_MI50_EGEMM17", "0", 1);
        m.init_h(T);
        m.run(T);
        const std::vector<float> old_h = m.get_h(T);
        const int old_rec = trace.reconstructs;
        assert(same_events(trace.evs, expected_events(T, false)));
        assert(gate_sizes == expected_gate(T, false));
        assert(old_rec == ((T + 255) / 256) * (kOut / 1280));

        setenv("DS4_MI50_EGEMM17", "1", 1);
        m.init_h(T);
        m.run(T);
        const std::vector<float> new_h = m.get_h(T);
        const int new_rec = trace.reconstructs;
        assert(same_events(trace.evs, expected_events(T, kGfx906)));
        assert(gate_sizes == expected_gate(T, kGfx906));
        if (kGfx906) {
            assert(new_rec == ((T + 767) / 768) * (kOut / 1280));
            new_last = new_rec;
        } else {
            assert(new_rec == old_rec);
            assert(m.get_h(T) == old_h);
        }
        assert(old_h == new_h);
        old_last = old_rec;
    }
    if (kGfx906) {
        assert(old_last == 12 * 20 && new_last == 4 * 20);  // 3049 rows: 12 -> 4 decodes per tile
    }
    // Other Engram layer index/slot and non-GGUF reconstruction path.
    setenv("DS4_MI50_EGEMM17", "0", 1);
    m.init_h(300);
    m.run(300, 1, 1, 1, 0);
    const auto h0 = m.get_h(300);
    setenv("DS4_MI50_EGEMM17", "1", 1);
    m.init_h(300);
    m.run(300, 1, 1, 1, 0);
    assert(h0 == m.get_h(300));
    assert(same_events(trace.evs, expected_events(300, kGfx906)));
}

void env_and_header() {
    Model m;
    setenv("DS4_MI50_EGEMM17", "1", 1);
    m.init_h(300);
    m.run(300);
    const auto h_reference = m.get_h(300);
    for (const char* v : {"", "0", "2", "yes"}) {
        setenv("DS4_MI50_EGEMM17", v, 1);
        m.init_h(300);
        m.run(300);
        assert(same_events(trace.evs, expected_events(300, false)));
        assert(m.get_h(300) == h_reference);
    }
    unsetenv("DS4_MI50_EGEMM17");
    m.init_h(300);
    m.run(300);
    assert(same_events(trace.evs, expected_events(300, false)));
    setenv("DS4_MI50_EGEMM17", "1", 1);
    m.init_h(300);
    m.run(300);
    assert(same_events(trace.evs, expected_events(300, kGfx906)));
    assert(m.get_h(300) == h_reference);
}

struct HeaderTest {
    std::unique_ptr<uint8_t[]> arena;
    Chunk c;
    static constexpr size_t kSlabUsed = (size_t) 768 * (kWidth * 2 + (size_t) kOut * 4);  // 84 MiB
    HeaderTest() : arena(new uint8_t[(size_t) 192u << 20]) {
        reset();
    }
    void reset() {
        c = Chunk{};
        c.C = kMaxC;
        c.A = 768;
        c.HQ = 32768;
        c.w16_elems = (size_t) 8u << 20;
        c.o = reinterpret_cast<float*>(arena.get());
        c.eg_rows = arena.get() + ((size_t) 100u << 20);
        c.eg_x = reinterpret_cast<float*>(arena.get() + ((size_t) 104u << 20));
        c.w16 = reinterpret_cast<uint16_t*>(arena.get() + ((size_t) 112u << 20));
        c.h = reinterpret_cast<float*>(arena.get() + ((size_t) 136u << 20));
    }
    bool plan(int T = 256) {
        Engram17View v;
        return strata::ds4::egemm17_plan(c, kH, kD, kCols, kEhd, kOut, kWidth, T, v);
    }
    void bad() {
        assert(!plan());
        reset();
    }
};

void header_guards() {
    HeaderTest t;
    setenv("DS4_MI50_EGEMM17", "1", 1);
    Engram17View v;
    assert(strata::ds4::egemm17_plan(t.c, kH, kD, kCols, kEhd, kOut, kWidth, 256, v));
    assert(v.rows == 768 && v.piece == 256 && v.group == 256);
    assert(v.x16 == reinterpret_cast<uint16_t*>(t.c.o));
    const auto* xb = reinterpret_cast<uint8_t*>(v.x16);
    const auto* kb = reinterpret_cast<uint8_t*>(v.kv);
    assert(kb == xb + (size_t) 768 * kWidth * sizeof(uint16_t));
    assert(kb + (size_t) 768 * kOut * sizeof(float) ==
           reinterpret_cast<uint8_t*>(t.c.o) + HeaderTest::kSlabUsed);
    assert(HeaderTest::kSlabUsed == (size_t) 84u << 20);
    assert(strata::ds4::egemm17_overlap(xb, (size_t) 768 * kWidth * sizeof(uint16_t), kb,
                                        (size_t) 768 * kOut * sizeof(float)) == false);

    // Env gating.
    for (const char* ev : {"", "0", "2", "true"}) {
        setenv("DS4_MI50_EGEMM17", ev, 1);
        t.bad();
    }
    setenv("DS4_MI50_EGEMM17", "1", 1);

    // Wrong dimensions / weight shape / chunk and row bounds.
    for (int i = 0; i < 7; ++i) {
        Engram17View z;
        const int hc = i == 0 ? 3 : kH, dim = i == 1 ? 4096 : kD, cols = i == 2 ? 23 : kCols;
        const int ehd = i == 3 ? 128 : kEhd, wn = i == 4 ? kOut - 1 : kOut, wk = i == 5 ? kWidth + 1 : kWidth;
        const int T = i == 6 ? 0 : 256;
        assert(!strata::ds4::egemm17_plan(t.c, hc, dim, cols, ehd, wn, wk, T, z));
    }
    for (int badT : {-1, 0, kMaxC + 1})
        assert(!strata::ds4::egemm17_plan(t.c, kH, kD, kCols, kEhd, kOut, kWidth, badT, v));
    assert(strata::ds4::egemm17_plan(t.c, kH, kD, kCols, kEhd, kOut, kWidth, 300, v));
    t.c.C = 0;
    assert(!strata::ds4::egemm17_plan(t.c, kH, kD, kCols, kEhd, kOut, kWidth, 300, v));
    t.c.C = kMaxC;

    // Capacity: 22,020,096 floats is exactly 84 MiB.
    for (int a : {0, -1, 1, 512, 671}) {
        t.c.A = a;
        t.bad();
    }
    t.reset();
    t.c.A = 672;
    assert(t.plan());
    t.c.A = 768;
    t.c.HQ = 28671;
    t.bad();
    t.reset();
    t.c.HQ = 28672;
    assert(t.plan());
    t.reset();
    t.c.HQ = 0;
    t.bad();
    t.reset();
    t.c.w16_elems = (size_t) 128 * kWidth - 1;
    t.bad();
    t.reset();
    t.c.w16_elems = (size_t) 128 * kWidth;
    assert(t.plan());
    t.reset();

    // Alignment.
    t.c.o = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(t.c.o) + 4);
    t.bad();
    // Null live pointers.
    for (int i = 0; i < 5; ++i) {
        t.reset();
        if (i == 0) t.c.o = nullptr;
        if (i == 1) t.c.eg_rows = nullptr;
        if (i == 2) t.c.eg_x = nullptr;
        if (i == 3) t.c.w16 = nullptr;
        if (i == 4) t.c.h = nullptr;
        assert(!t.plan());
    }

    // Each live buffer overlapping any part of the c.o slab allocation.
    auto slab = reinterpret_cast<uint8_t*>(t.c.o);
    const size_t slab_bytes = (size_t) 768 * 32768 * sizeof(float);
    for (int pos : {0, (int) ((size_t) 40u << 20), (int) ((size_t) 90u << 20),
                    (int) (slab_bytes - 64)}) {
        t.reset();
        t.c.eg_rows = slab + pos;
        t.bad();
        t.reset();
        t.c.eg_x = reinterpret_cast<float*>(slab + pos);
        t.bad();
        t.reset();
        t.c.w16 = reinterpret_cast<uint16_t*>(slab + pos);
        t.bad();
        t.reset();
        t.c.h = reinterpret_cast<float*>(slab + pos);
        t.bad();
    }
    // Slab end: adjacent is allowed, one byte overlap is not.
    t.reset();
    t.c.eg_rows = slab + slab_bytes;
    assert(t.plan());
    t.reset();
    t.c.eg_rows = slab + slab_bytes - 1;
    t.bad();
    // Reverse containment: a live range that starts before but enters c.o.
    t.reset();
    t.c.eg_x = reinterpret_cast<float*>(slab + ((size_t) 80u << 20));
    t.bad();

    // Pairwise overlaps among eg_rows, eg_x, w16 and h.
    struct Pair { int a, b; };
    for (const Pair& p : {Pair{0, 1}, Pair{0, 2}, Pair{0, 3}, Pair{1, 2}, Pair{1, 3}, Pair{2, 3}}) {
        for (int dir = 0; dir < 2; ++dir) {
            t.reset();
            auto ptr = [&](int which) -> uint8_t* {
                if (which == 0) return t.c.eg_rows;
                if (which == 1) return reinterpret_cast<uint8_t*>(t.c.eg_x);
                if (which == 2) return reinterpret_cast<uint8_t*>(t.c.w16);
                return reinterpret_cast<uint8_t*>(t.c.h);
            };
            const int from = dir == 0 ? p.a : p.b;
            const int to = dir == 0 ? p.b : p.a;
            uint8_t* at = ptr(from) + 256;
            if (to == 0) t.c.eg_rows = at;
            if (to == 1) t.c.eg_x = reinterpret_cast<float*>(at);
            if (to == 2) t.c.w16 = reinterpret_cast<uint16_t*>(at);
            if (to == 3) t.c.h = reinterpret_cast<float*>(at);
            assert(!t.plan());
        }
    }
    t.reset();
    const size_t rows_bytes = (size_t) 256 * kCols * (kEhd + kEhd / 32);
    t.c.eg_x = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(t.c.eg_rows) + rows_bytes);
    assert(t.plan());
    t.reset();
    t.c.eg_x = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(t.c.eg_rows) + rows_bytes - 1);
    t.bad();
    // Compact16 places w16 and h back to back in the main area.
    t.reset();
    t.c.h = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(t.c.w16) +
                                    t.c.w16_elems * sizeof(uint16_t));
    assert(t.plan());
    t.c.h = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(t.c.w16) +
                                    t.c.w16_elems * sizeof(uint16_t) - 1);
    t.bad();
}

int main() {
    header_guards();
    parity_tails();
    env_and_header();
    projected_parity();
    std::puts(kGfx906 ? "egemm17: gfx906 path verified" : "egemm17: fallback path verified");
    return 0;
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class Egemm17Test(unittest.TestCase):
    def compile_run(self, source, *defines):
        flags = ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-I", str(SRC), "-fno-strict-aliasing"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="strata-egemm17-") as tmp:
            binary = Path(tmp) / "probe"
            subprocess.run([CXX, *flags, *defines, "-x", "c++", "-", "-o", str(binary)],
                           input=source, text=True, check=True)
            env = dict(os.environ)
            env.pop("DS4_MI50_EGEMM17", None)
            env.pop("DS4_MI50_EGUNIQUE17", None)
            subprocess.run([str(binary)], cwd=tmp, timeout=180, check=True, env=env)

    def test_mocked_parity_and_guards(self):
        source = harness()
        for defines in [(), ("-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906")]:
            with self.subTest(defines=defines):
                self.compile_run(source, *defines)


if __name__ == "__main__":
    unittest.main()
