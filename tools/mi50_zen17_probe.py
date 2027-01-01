#!/usr/bin/env python3
"""Faithful standalone CPU microbenchmark for active DeepSeek-V4.1-Flash 1214 IQ2_XS kernels.

Extracts / compiles the actual hot C++ fragments from:
  - ds4_xxs_zen2.hpp  (IQ2_XXS, type 16, 29/40 layers, nt=1,2)
  - ds4_q3_zen2.hpp   (Q3_K,    type 11, 40/40 layers, nt=1)
  - ds4_cpu12_q3.hpp  (Q3_K,    type 11, 40/40 layers, nt=2)
  - iq_avx2_rows.inl  (IQ2_S,   type 22, 3/40 layers; Q3_K, type 11, nt>=1)
  - dot_avx2.cpp      (IQ2_XS,  type 17, 8/40 layers, nt=1..6; IQ2_XXS, nt>=3)

And benchmarks opt-in zen17 candidates (0-ULP bit-identical to ggml scalar reference):
  - iq2s_zen17  (type 22: register-only 10-bit indices + register scale unpack + add-0x7f signs)
  - q3k_zen17   (type 11: precomputed 4*q8 offset -> 1 maddubs per 32 weights, nt=1..4)
  - iq2xs_zen17 (type 17: 4-chain acc / tuned prefetch / in-reg scale unpack)
  - iq2xxs_zen17(type 16: xxs_zen2 generalized to nt=1..4 with optional prefetch)

Usage:
  python3 tools/mi50_zen17_probe.py [--cc g++] [--threads 1,8] [--mbs 256,1] [--reps 7]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CPP_SOURCE = r'''
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "strata/quant/strata-quant-common.h"
#include "ds4_xxs_zen2.hpp"
#include "ds4_q3_zen2.hpp"
#include "ds4_cpu12_q3.hpp"
#include "ds4_pool.hpp"

#define Z17_AVX2 __attribute__((target("avx2,fma,f16c")))

namespace {

constexpr int QK = 256;
constexpr int E_DIM = 5120;
constexpr int FF_DIM = 2304;
constexpr int E_NB = E_DIM / QK;    // 20
constexpr int FF_NB = FF_DIM / QK;  // 9
constexpr int GU_TILE = 48;         // DS4_IQ_GATE_ROWS=48
constexpr int DN_TILE = 64;         // RB=64

constexpr size_t Q8K_BYTES = 292;
constexpr size_t IQ2XXS_BB = 66;
constexpr size_t IQ2XS_BB  = 74;
constexpr size_t IQ2S_BB   = 82;
constexpr size_t Q3K_BB    = 110;

struct q8_K_blk {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(q8_K_blk) == Q8K_BYTES);

inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

Z17_AVX2 inline float h2f(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

Z17_AVX2 inline float hsum8(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

Z17_AVX2 inline __m256i iq_load4_64(const uint64_t* tab, uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    const __m128d lo = _mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64((const __m128i*)(tab + i0))), (const double*)(tab + i1));
    const __m128d hi = _mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64((const __m128i*)(tab + i2))), (const double*)(tab + i3));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(lo)), _mm_castpd_si128(hi), 1);
}

// =========================================================================
// Exact scalar ggml references (0-ULP oracle)
// =========================================================================
static float fp16_to_f32_ref(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t b;
    if (e == 0) {
        const float f = (float) m * 5.9604644775390625e-8f;
        std::memcpy(&b, &f, 4);
        b |= s;
    } else if (e == 31) {
        b = s | 0x7f800000u | (m << 13);
    } else {
        b = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

static float ref_hsum8(float s[8]) {
    s[0] += s[4]; s[1] += s[5]; s[2] += s[6]; s[3] += s[7];
    s[0] += s[2]; s[1] += s[3];
    s[0] += s[1];
    return s[0];
}

static float ref_iq2_xxs(const uint8_t* row, int nb, const uint8_t* act) {
    float acc[8] = {};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = row + (size_t) i * IQ2XXS_BB;
        const auto* y = (const q8_K_blk*) (act + (size_t) i * Q8K_BYTES);
        const float dx = fp16_to_f32_ref(u16(blk));
        int sumi[8] = {};
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* q = blk + 2 + 8 * ib;
            const uint32_t a0 = u32(q), a1 = u32(q + 4);
            const int sc = 2 * (int)(a1 >> 28) + 1;
            int p16[16] = {};
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = iq2xxs_grid[(a0 >> (8 * l)) & 255u];
                const uint8_t sgn = ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
                for (int j = 0; j < 8; ++j) {
                    const int gv = (int)((g >> (8 * j)) & 255u);
                    const uint8_t qbyte = (uint8_t) y->qs[32 * ib + 8 * l + j];
                    const int qv = (int)(int8_t)((sgn & (1u << j)) ? (uint8_t)(0u - qbyte) : qbyte);
                    p16[4 * l + (j >> 1)] += gv * qv;
                }
            }
            for (int k = 0; k < 8; ++k) sumi[k] += (p16[2 * k] + p16[2 * k + 1]) * sc;
        }
        const float d = dx * y->d;
        for (int k = 0; k < 8; ++k) acc[k] = std::fma(d, (float) sumi[k], acc[k]);
    }
    return 0.125f * ref_hsum8(acc);
}

static float ref_iq2_xs(const uint8_t* row, int nb, const uint8_t* act) {
    float acc[8] = {};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = row + (size_t) i * IQ2XS_BB;
        const auto* y = (const q8_K_blk*) (act + (size_t) i * Q8K_BYTES);
        const float dx = fp16_to_f32_ref(u16(blk));
        int sumi[8] = {};
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t sb = blk[66 + ib];
            const int sc0 = 2 * (sb & 15) + 1;
            const int sc1 = 2 * (sb >> 4) + 1;
            int p16[16] = {};
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = u16(blk + 2 + 2 * (4 * ib + l));
                const uint64_t g = iq2xs_grid[v & 511u];
                const uint8_t sgn = ksigns_iq2xs[v >> 9];
                for (int j = 0; j < 8; ++j) {
                    const int gv = (int)((g >> (8 * j)) & 255u);
                    const uint8_t qbyte = (uint8_t) y->qs[32 * ib + 8 * l + j];
                    const int qv = (int)(int8_t)((sgn & (1u << j)) ? (uint8_t)(0u - qbyte) : qbyte);
                    p16[4 * l + (j >> 1)] += gv * qv;
                }
            }
            for (int k = 0; k < 8; ++k) {
                const int sc = k < 4 ? sc0 : sc1;
                sumi[k] += (p16[2 * k] + p16[2 * k + 1]) * sc;
            }
        }
        const float d = dx * y->d;
        for (int k = 0; k < 8; ++k) acc[k] = std::fma(d, (float) sumi[k], acc[k]);
    }
    return 0.125f * ref_hsum8(acc);
}

static float ref_iq2_s(const uint8_t* row, int nb, const uint8_t* act) {
    float acc[8] = {};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = row + (size_t) i * IQ2S_BB;
        const auto* y = (const q8_K_blk*) (act + (size_t) i * Q8K_BYTES);
        const float dx = fp16_to_f32_ref(u16(blk));
        int sumi[8] = {};
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t h = blk[66 + ib];
            const uint8_t sb = blk[74 + ib];
            const int sc0 = 2 * (sb & 15) + 1;
            const int sc1 = 2 * (sb >> 4) + 1;
            int p16[16] = {};
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = blk[2 + 4 * ib + l] | (((h >> (2 * l)) & 3u) << 8);
                const uint64_t g = iq2s_grid[idx];
                const uint8_t sgn = blk[34 + 4 * ib + l];
                for (int j = 0; j < 8; ++j) {
                    const int gv = (int)((g >> (8 * j)) & 255u);
                    const uint8_t qbyte = (uint8_t) y->qs[32 * ib + 8 * l + j];
                    const int qv = (int)(int8_t)((sgn & (1u << j)) ? (uint8_t)(0u - qbyte) : qbyte);
                    p16[4 * l + (j >> 1)] += gv * qv;
                }
            }
            for (int k = 0; k < 8; ++k) {
                const int sc = k < 4 ? sc0 : sc1;
                sumi[k] += (p16[2 * k] + p16[2 * k + 1]) * sc;
            }
        }
        const float d = dx * y->d;
        for (int k = 0; k < 8; ++k) acc[k] = std::fma(d, (float) sumi[k], acc[k]);
    }
    return 0.125f * ref_hsum8(acc);
}

static float ref_q3_k(const uint8_t* row, int nb, const uint8_t* act) {
    float acc[8] = {};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* w = row + (size_t) i * Q3K_BB;
        const auto* y = (const q8_K_blk*) (act + (size_t) i * Q8K_BYTES);
        const float dw = fp16_to_f32_ref(u16(w + 108));
        int dot[8] = {};
        for (int j = 0; j < 256; ++j) {
            const int s = j / 16;
            const int scale = ((w[96 + s % 8] >> (4 * (s / 8))) & 15) +
                              (((w[104 + s % 4] >> (2 * (s / 4))) & 3) << 4) - 32;
            const int code = ((w[32 + 32 * (j / 128) + j % 32] >> (2 * ((j / 32) % 4))) & 3)
                             - ((w[j % 32] >> (j / 32)) & 1 ? 0 : 4);
            dot[(j / 4) % 8] += scale * code * (int) y->qs[j];
        }
        const float d = dw * y->d;
        for (int k = 0; k < 8; ++k) acc[k] = std::fma(d, (float) dot[k], acc[k]);
    }
    return ref_hsum8(acc);
}

// =========================================================================
// Shared tables matching repo dot_avx2.cpp and iq_avx2.cpp
// =========================================================================
alignas(32) static const uint8_t k_iq2_sign_shuf[8][32] = {
    { 0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,   0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1},
    { 2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,   2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3},
    { 8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,   8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9},
    {10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,  10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11},
    { 4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,   4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5},
    { 6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,   6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7},
    {12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,  12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13},
    {14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15,  14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15},
};
alignas(32) static const uint8_t k_iq2xs_sc_shuf[8][32] = {
    { 0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1,   0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1},
    { 2, 3, 2, 3, 2, 3, 2, 3,  2, 3, 2, 3, 2, 3, 2, 3,   2, 3, 2, 3, 2, 3, 2, 3,  2, 3, 2, 3, 2, 3, 2, 3},
    { 4, 5, 4, 5, 4, 5, 4, 5,  4, 5, 4, 5, 4, 5, 4, 5,   4, 5, 4, 5, 4, 5, 4, 5,  4, 5, 4, 5, 4, 5, 4, 5},
    { 6, 7, 6, 7, 6, 7, 6, 7,  6, 7, 6, 7, 6, 7, 6, 7,   6, 7, 6, 7, 6, 7, 6, 7,  6, 7, 6, 7, 6, 7, 6, 7},
    { 8, 9, 8, 9, 8, 9, 8, 9,  8, 9, 8, 9, 8, 9, 8, 9,   8, 9, 8, 9, 8, 9, 8, 9,  8, 9, 8, 9, 8, 9, 8, 9},
    {10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11,  10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11},
    {12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13,  12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13},
    {14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15,  14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15},
};

struct HiSpread {
    uint64_t iq2s[256];
    constexpr HiSpread() : iq2s{} {
        for (int h = 0; h < 256; ++h) {
            uint64_t r2 = 0;
            for (int k = 0; k < 4; ++k) r2 |= (uint64_t)((h >> (2 * k)) & 3) << (8 * k);
            iq2s[h] = r2;
        }
    }
};
static constexpr HiSpread hi_spread{};

struct ScaleVecs {
    int16_t s16[256][16];
    constexpr ScaleVecs() : s16{} {
        for (int b = 0; b < 256; ++b)
            for (int l = 0; l < 8; ++l) {
                s16[b][l] = (int16_t)(2 * (b & 15) + 1);
                s16[b][l + 8] = (int16_t)(2 * (b >> 4) + 1);
            }
    }
};
static constexpr ScaleVecs scale_vecs{};

// =========================================================================
// 1. IQ2_S (type 22): baseline Fmt32<22> vs gather Fmt32<122> vs zen17
// =========================================================================
Z17_AVX2 inline __m256i sgn_vec_at_base(const uint8_t* p) {
    const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int) u32(p)),
                                             _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                                              2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel), _mm256_set1_epi8(1));
}

template <int NT, bool GATHER>
Z17_AVX2 void iq2s_base(const uint8_t* w0, size_t rb, int nb, const void* const* acts, float* const* out, int r0, int r1) {
    constexpr int A = NT == 1 ? 4 : NT == 2 ? 2 : 1;
    const q8_K_blk* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const q8_K_blk*) acts[t];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w0 + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * IQ2S_BB;
            __m256i acci[NT][A];
            for (int t = 0; t < NT; ++t)
                for (int a = 0; a < A; ++a) acci[t][a] = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j)
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* qs = b + 2 + 8 * j + 4 * half;
                    const uint32_t h = b[66 + 2 * j + half];
                    __m256i g;
                    if constexpr (GATHER) {
                        const __m128i idx = _mm_or_si128(
                            _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) u32(qs))),
                            _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32((int) h), _mm_setr_epi32(8, 6, 4, 2)), _mm_set1_epi32(0x300)));
                        g = _mm256_i32gather_epi64((const long long*) iq2s_grid, idx, 8);
                    } else {
                        const __m128i lo = _mm_loadl_epi64((const __m128i*) qs);
                        const __m128i hi = _mm_cvtsi64_si128((long long) hi_spread.iq2s[h]);
                        alignas(16) uint16_t sp[8];
                        _mm_store_si128((__m128i*) sp, _mm_unpacklo_epi8(lo, hi));
                        g = _mm256_set_epi64x((long long) iq2s_grid[sp[3]], (long long) iq2s_grid[sp[2]],
                                              (long long) iq2s_grid[sp[1]], (long long) iq2s_grid[sp[0]]);
                    }
                    const __m256i sgn = sgn_vec_at_base(b + 2 + 32 + 8 * j + 4 * half);
                    const __m256i sc = _mm256_loadu_si256((const __m256i*) scale_vecs.s16[b[74 + 2 * j + half]]);
                    const int off = 64 * j + 32 * half;
                    for (int t = 0; t < NT; ++t) {
                        const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
                        const __m256i ys = _mm256_sign_epi8(yv, sgn);
                        acci[t][(2 * j + half) % A] = _mm256_add_epi32(acci[t][(2 * j + half) % A],
                                                                       _mm256_madd_epi16(_mm256_maddubs_epi16(g, ys), sc));
                    }
                }
            const float dx = h2f(u16(b));
            for (int t = 0; t < NT; ++t) {
                for (int a = 1; a < A; ++a) acci[t][0] = _mm256_add_epi32(acci[t][0], acci[t][a]);
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acci[t][0]), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = 0.125f * hsum8(accf[t]);
    }
}

template <int NT, int PF = 0, bool GATHER = false>
Z17_AVX2 void iq2s_zen17(const uint8_t* w0, size_t rb, int nb, const void* const* acts, float* const* out, int r0, int r1) {
    const __m256i sh = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i k7f = _mm256_set1_epi8(0x7F);
    const __m128i k0f = _mm_set1_epi8(0x0F);
    const __m128i one8 = _mm_set1_epi8(1);
    const __m128i hshift = _mm_setr_epi32(8, 6, 4, 2);
    const __m128i hmask = _mm_set1_epi32(0x300);
    const q8_K_blk* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const q8_K_blk*) acts[t];

    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w0 + (size_t) r * rb;
        if constexpr (PF > 0) {
            if (r + 1 < r1) _mm_prefetch((const char*)(row + rb), _MM_HINT_T0);
        }
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * IQ2S_BB;
            if constexpr (PF > 0) {
                if (i + PF < nb) _mm_prefetch((const char*)(b + PF * IQ2S_BB), _MM_HINT_T0);
            }
            const __m128i sc8 = _mm_loadl_epi64((const __m128i*) (b + 74));
            const __m128i lo = _mm_and_si128(sc8, k0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(sc8, 4), k0f);
            __m128i lh = _mm_unpacklo_epi64(lo, hi);
            lh = _mm_or_si128(_mm_add_epi8(lh, lh), one8);
            const __m256i Z = _mm256_cvtepu8_epi16(lh);
            const uint64_t qh8 = u64(b + 66);

            __m256i sum0[NT], sum1[NT];
            for (int t = 0; t < NT; ++t) sum0[t] = sum1[t] = _mm256_setzero_si256();
            #pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                const uint32_t h = (uint32_t)((qh8 >> (8 * c)) & 0xffu);
                __m256i g;
                if constexpr (GATHER) {
                    const uint32_t q4 = u32(b + 2 + 4 * c);
                    const __m128i idx = _mm_or_si128(
                        _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) q4)),
                        _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32((int) h), hshift), hmask));
                    g = _mm256_i32gather_epi64((const long long*) iq2s_grid, idx, 8);
                } else {
                    const uint8_t* qs = b + 2 + 4 * c;
                    g = iq_load4_64(iq2s_grid,
                        qs[0] | ((h << 8) & 0x300u),
                        qs[1] | ((h << 6) & 0x300u),
                        qs[2] | ((h << 4) & 0x300u),
                        qs[3] | ((h << 2) & 0x300u));
                }
                const __m256i S = _mm256_shuffle_epi8(_mm256_set1_epi32((int) u32(b + 34 + 4 * c)), sh);
                const __m256i sg = _mm256_add_epi8(_mm256_and_si256(S, bitsel), k7f);
                const __m256i sc = _mm256_shuffle_epi8(Z, _mm256_load_si256((const __m256i*) k_iq2xs_sc_shuf[c]));
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8s = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * c)), sg);
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, q8s), sc);
                    if (c & 1) sum1[t] = _mm256_add_epi32(sum1[t], p);
                    else sum0[t] = _mm256_add_epi32(sum0[t], p);
                }
            }
            const float dx = h2f(u16(b));
            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d),
                                          _mm256_cvtepi32_ps(_mm256_add_epi32(sum0[t], sum1[t])), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = 0.125f * hsum8(accf[t]);
    }
}

// =========================================================================
// 2. Q3_K (type 11): baseline iq_avx2_rows.inl vs q3k_zen17 (offset maddubs)
// =========================================================================
template <int NT>
Z17_AVX2 void q3k_base(const uint8_t* w, size_t rb, int nb, const void* const* act, float* const* out, int r0, int r1) {
    static const uint8_t k_sh[128] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    };
    const __m256i sh0 = _mm256_loadu_si256((const __m256i*) (k_sh + 0));
    const __m256i sh1 = _mm256_loadu_si256((const __m256i*) (k_sh + 32));
    const __m256i sh2 = _mm256_loadu_si256((const __m256i*) (k_sh + 64));
    const __m256i sh3 = _mm256_loadu_si256((const __m256i*) (k_sh + 96));
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i mone = _mm256_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    const q8_K_blk* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const q8_K_blk*) act[t];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * Q3K_BB;
            const float dw = h2f(u16(blk + 108));
            uint32_t aux[3];
            std::memcpy(aux, blk + 96, 12);
            __m128i scales128 = _mm_set_epi32(
                (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
                (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
                (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
                (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
            scales128 = _mm_sub_epi8(scales128, m32);
            const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
            const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
            const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
            const __m256i scales[2] = {
                _mm256_inserti128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
                _mm256_inserti128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1),
            };
            const __m256i hbits = _mm256_loadu_si256((const __m256i*) blk);
            const uint8_t* q3 = blk + 32;
            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
            int bit = 0;
            for (int j = 0; j < 2; ++j) {
                const __m256i q3bits = _mm256_loadu_si256((const __m256i*) (q3 + 32 * j));
                const __m256i q3l_0 = _mm256_and_si256(q3bits, m3);
                const __m256i q3h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
                ++bit;
                const __m256i q3l_1 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3);
                const __m256i q3h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
                ++bit;
                const __m256i q3l_2 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3);
                const __m256i q3h_2 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
                ++bit;
                const __m256i q3l_3 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3);
                const __m256i q3h_3 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
                ++bit;
                const __m256i sc_0 = _mm256_shuffle_epi8(scales[j], sh0);
                const __m256i sc_1 = _mm256_shuffle_epi8(scales[j], sh1);
                const __m256i sc_2 = _mm256_shuffle_epi8(scales[j], sh2);
                const __m256i sc_3 = _mm256_shuffle_epi8(scales[j], sh3);
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 128 * j;
                    const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) (q8 + 0));
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (q8 + 32));
                    const __m256i q8_2 = _mm256_loadu_si256((const __m256i*) (q8 + 64));
                    const __m256i q8_3 = _mm256_loadu_si256((const __m256i*) (q8 + 96));
                    __m256i p16_0 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l_0, q8_0), _mm256_maddubs_epi16(q3h_0, q8_0));
                    __m256i p16_1 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l_1, q8_1), _mm256_maddubs_epi16(q3h_1, q8_1));
                    __m256i p16_2 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l_2, q8_2), _mm256_maddubs_epi16(q3h_2, q8_2));
                    __m256i p16_3 = _mm256_sub_epi16(_mm256_maddubs_epi16(q3l_3, q8_3), _mm256_maddubs_epi16(q3h_3, q8_3));
                    p16_0 = _mm256_madd_epi16(sc_0, p16_0);
                    p16_1 = _mm256_madd_epi16(sc_1, p16_1);
                    p16_2 = _mm256_madd_epi16(sc_2, p16_2);
                    p16_3 = _mm256_madd_epi16(sc_3, p16_3);
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_add_epi32(p16_0, p16_1), _mm256_add_epi32(p16_2, p16_3)));
                }
            }
            for (int t = 0; t < NT; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * dw), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(acc[t]);
    }
}

// Generalized Q3_K zen17: precomputed 4*q8 offset per tile, single maddubs per 32 weights, NT=1..4
template <int NT> struct Q3Z17Group { __m256i q[NT], offset[NT]; };

template <int G, int NT>
Z17_AVX2 inline void q3k_zen17_group(__m256i lo, __m256i high, __m256i sc, const Q3Z17Group<NT>& a, __m256i (&dot)[NT]) {
    constexpr int shift = 2 * (G & 3);
    constexpr int idx = 4 * (G & 3);
    const __m256i sel = _mm256_set_m128i(_mm_set1_epi16((idx + 2) | ((idx + 3) << 8)),
                                         _mm_set1_epi16(idx | ((idx + 1) << 8)));
    const __m256i low = _mm256_and_si256(_mm256_srli_epi16(lo, shift), _mm256_set1_epi8(3));
    if constexpr (G >= 2) high = _mm256_srli_epi16(high, G - 2);
    else high = _mm256_slli_epi16(high, 2 - G);
    const __m256i u = _mm256_or_si256(low, _mm256_and_si256(high, _mm256_set1_epi8(4)));
    const __m256i s = _mm256_shuffle_epi8(sc, sel);
    for (int t = 0; t < NT; ++t) {
        const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(u, a.q[t]), a.offset[t]);
        dot[t] = _mm256_add_epi32(dot[t], _mm256_madd_epi16(p, s));
    }
}

template <int NT>
Z17_AVX2 void q3k_zen17(const uint8_t* weights, size_t rb, int nb, const void* const* act, float* const* out, int r0, int r1) {
    Q3Z17Group<NT> packed[FF_NB][8];
    float scale[FF_NB][NT];
    const __m256i four = _mm256_set1_epi8(4);
    for (int i = 0; i < nb; ++i) {
        for (int t = 0; t < NT; ++t) {
            const auto* src = static_cast<const uint8_t*>(act[t]) + (size_t) i * Q8K_BYTES;
            std::memcpy(&scale[i][t], src, sizeof(float));
            for (int j = 0; j < 8; ++j) {
                packed[i][j].q[t] = _mm256_loadu_si256((const __m256i*) (src + 4 + 32 * j));
                packed[i][j].offset[t] = _mm256_maddubs_epi16(four, packed[i][j].q[t]);
            }
        }
    }
    for (int r = r0; r < r1; ++r) {
        __m256 sum[NT];
        for (int t = 0; t < NT; ++t) sum[t] = _mm256_setzero_ps();
        const uint8_t* row = weights + (size_t) r * rb;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b = row + (size_t) i * Q3K_BB;
            const __m256i high = _mm256_loadu_si256((const __m256i*) b);
            const __m256i sc = strata::ds4::gguf::q3_zen2::unpack_scales(b);
            const __m256i sc0 = _mm256_permute4x64_epi64(sc, 0x44);
            const __m256i sc1 = _mm256_permute4x64_epi64(sc, 0xee);
            __m256i dot[NT];
            for (int t = 0; t < NT; ++t) dot[t] = _mm256_setzero_si256();
            const __m256i lo0 = _mm256_loadu_si256((const __m256i*) (b + 32));
            q3k_zen17_group<0, NT>(lo0, high, sc0, packed[i][0], dot);
            q3k_zen17_group<1, NT>(lo0, high, sc0, packed[i][1], dot);
            q3k_zen17_group<2, NT>(lo0, high, sc0, packed[i][2], dot);
            q3k_zen17_group<3, NT>(lo0, high, sc0, packed[i][3], dot);
            const __m256i lo1 = _mm256_loadu_si256((const __m256i*) (b + 64));
            q3k_zen17_group<4, NT>(lo1, high, sc1, packed[i][4], dot);
            q3k_zen17_group<5, NT>(lo1, high, sc1, packed[i][5], dot);
            q3k_zen17_group<6, NT>(lo1, high, sc1, packed[i][6], dot);
            q3k_zen17_group<7, NT>(lo1, high, sc1, packed[i][7], dot);
            const float dw = h2f(u16(b + 108));
            for (int t = 0; t < NT; ++t)
                sum[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * scale[i][t]), _mm256_cvtepi32_ps(dot[t]), sum[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(sum[t]);
    }
}

// =========================================================================
// 3. IQ2_XS (type 17): dot_avx2 baseline vs zen17 (no-pf / pf=3 / 4-acc)
// =========================================================================
template <int T, int PF = 6, int ACC = 2>
Z17_AVX2 void iq2xs_impl(const uint8_t* w0, size_t rb, int nb, const void* const* acts, float* const* out, int r0, int r1) {
    const __m256i k0f = _mm256_set1_epi8(0x0F);
    const __m256i k_par = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0,-128,-128,0,-128,0,0,-128,-128,0,0,-128,0,-128,-128,0));
    const __m256i tsh = _mm256_setr_epi8(
        0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15,
        0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15);
    const __m256i bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i k7f = _mm256_set1_epi8(0x7F);
    const __m128i k0f_128 = _mm_set1_epi8(0x0F);
    const __m128i one8_128 = _mm_set1_epi8(1);
    const q8_K_blk* y[T];
    for (int t = 0; t < T; ++t) y[t] = (const q8_K_blk*) acts[t];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w0 + (size_t) r * rb;
        if constexpr (PF > 0) {
            if (r + 1 < r1) _mm_prefetch((const char*)(row + rb), _MM_HINT_T0);
        }
        __m256 accf[T];
        for (int t = 0; t < T; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * IQ2XS_BB;
            if constexpr (PF > 0) _mm_prefetch((const char*)(blk + PF * IQ2XS_BB), _MM_HINT_T0);
            const __m256i Q0 = _mm256_loadu_si256((const __m256i*) (blk + 2));
            const __m256i Q1 = _mm256_loadu_si256((const __m256i*) (blk + 34));
            const __m256i f = _mm256_packus_epi16(_mm256_srli_epi16(Q0, 9), _mm256_srli_epi16(Q1, 9));
            const __m256i s8 = _mm256_or_si256(f, _mm256_shuffle_epi8(k_par, _mm256_and_si256(_mm256_xor_si256(f, _mm256_srli_epi16(f, 4)), k0f)));
            const __m256i T_sg = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s8, tsh), 0xD8);
            const __m128i sc8 = _mm_loadl_epi64((const __m128i*) (blk + 66));
            const __m128i lo = _mm_and_si128(sc8, k0f_128);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(sc8, 4), k0f_128);
            __m128i lh = _mm_unpacklo_epi64(lo, hi);
            lh = _mm_or_si128(_mm_add_epi8(lh, lh), one8_128);
            const __m256i Z = _mm256_cvtepu8_epi16(lh);
            __m256i sum[T][ACC];
            for (int t = 0; t < T; ++t)
                for (int a = 0; a < ACC; ++a) sum[t][a] = _mm256_setzero_si256();
            #pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                uint64_t w4 = u64(blk + 2 + 8 * c);
                const __m256i g = iq_load4_64(iq2xs_grid,
                    (uint32_t)(w4 & 511u), (uint32_t)((w4 >> 16) & 511u),
                    (uint32_t)((w4 >> 32) & 511u), (uint32_t)((w4 >> 48) & 511u));
                const __m256i S = _mm256_shuffle_epi8(T_sg, _mm256_load_si256((const __m256i*) k_iq2_sign_shuf[c]));
                const __m256i sg = _mm256_add_epi8(_mm256_and_si256(S, bitsel), k7f);
                const __m256i sc = _mm256_shuffle_epi8(Z, _mm256_load_si256((const __m256i*) k_iq2xs_sc_shuf[c]));
                for (int t = 0; t < T; ++t) {
                    const __m256i q8s = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * c)), sg);
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, q8s), sc);
                    sum[t][c % ACC] = _mm256_add_epi32(sum[t][c % ACC], p);
                }
            }
            const float dx = h2f(u16(blk));
            for (int t = 0; t < T; ++t) {
                __m256i st = sum[t][0];
                for (int a = 1; a < ACC; ++a) st = _mm256_add_epi32(st, sum[t][a]);
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(st), accf[t]);
            }
        }
        for (int t = 0; t < T; ++t) out[t][r] = 0.125f * hsum8(accf[t]);
    }
}

// =========================================================================
// 4. IQ2_XXS (type 16): xxs_zen2 (active nt=1,2) vs dot_avx2 (active nt>=3)
// =========================================================================
template <int T, int PF = 6>
Z17_AVX2 void iq2xxs_dot(const uint8_t* w0, size_t rb, int nb, const void* const* acts, float* const* out, int r0, int r1) {
    const __m256i m_lo14 = _mm256_set1_epi32(0x00003FFF);
    const __m256i m_hi14 = _mm256_set1_epi32(0x0FFFC000);
    const __m256i m_lo7  = _mm256_set1_epi32(0x007F007F);
    const __m256i m_hi7  = _mm256_set1_epi32(0x3F803F80);
    const __m256i k0f    = _mm256_set1_epi8(0x0F);
    const __m256i k_par  = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0,-128,-128,0,-128,0,0,-128,-128,0,0,-128,0,-128,-128,0));
    const __m256i tsh    = _mm256_setr_epi8(
        0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15,
        0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15);
    const __m256i bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i k7f    = _mm256_set1_epi8(0x7F);
    const __m256i one32  = _mm256_set1_epi32(1);
    const q8_K_blk* y[T];
    for (int t = 0; t < T; ++t) y[t] = (const q8_K_blk*) acts[t];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w0 + (size_t) r * rb;
        if constexpr (PF > 0) {
            if (r + 1 < r1) _mm_prefetch((const char*)(row + rb), _MM_HINT_T0);
        }
        __m256 accf[T];
        for (int t = 0; t < T; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * IQ2XXS_BB;
            if constexpr (PF > 0) _mm_prefetch((const char*)(blk + PF * IQ2XXS_BB), _MM_HINT_T0);
            const uint8_t* qs = blk + 2;
            const __m256i A = _mm256_loadu_si256((const __m256i*) qs);
            const __m256i B = _mm256_loadu_si256((const __m256i*) (qs + 32));
            const __m256i W = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(A), _mm256_castsi256_ps(B), 0xDD));
            const __m256i v = _mm256_or_si256(_mm256_and_si256(W, m_lo14), _mm256_slli_epi32(_mm256_and_si256(W, m_hi14), 2));
            const __m256i f = _mm256_or_si256(_mm256_and_si256(v, m_lo7), _mm256_slli_epi32(_mm256_and_si256(v, m_hi7), 1));
            const __m256i s8 = _mm256_or_si256(f, _mm256_shuffle_epi8(k_par, _mm256_and_si256(_mm256_xor_si256(f, _mm256_srli_epi16(f, 4)), k0f)));
            const __m256i T_sg = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s8, tsh), 0xD8);
            __m256i sc32 = _mm256_or_si256(_mm256_srli_epi32(W, 27), one32);
            sc32 = _mm256_or_si256(sc32, _mm256_slli_epi32(sc32, 16));
            const __m256i S0 = _mm256_permute2x128_si256(sc32, sc32, 0x00);
            const __m256i S1 = _mm256_permute2x128_si256(sc32, sc32, 0x11);
            __m256i sum0[T], sum1[T];
            for (int t = 0; t < T; ++t) sum0[t] = sum1[t] = _mm256_setzero_si256();
            #pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) {
                const uint8_t* ip = qs + 8 * c;
                const __m256i g = iq_load4_64(iq2xxs_grid, ip[0], ip[1], ip[2], ip[3]);
                const __m256i S = _mm256_shuffle_epi8(T_sg, _mm256_load_si256((const __m256i*) k_iq2_sign_shuf[c]));
                const __m256i sg = _mm256_add_epi8(_mm256_and_si256(S, bitsel), k7f);
                const __m256i Sh = (c & 2) ? S1 : S0;
                const __m256i sc = (c & 4) ? ((c & 1) ? _mm256_shuffle_epi32(Sh, 0xFF) : _mm256_shuffle_epi32(Sh, 0xAA))
                                           : ((c & 1) ? _mm256_shuffle_epi32(Sh, 0x55) : _mm256_shuffle_epi32(Sh, 0x00));
                for (int t = 0; t < T; ++t) {
                    const __m256i q8s = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * c)), sg);
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, q8s), sc);
                    if (c & 1) sum1[t] = _mm256_add_epi32(sum1[t], p);
                    else sum0[t] = _mm256_add_epi32(sum0[t], p);
                }
            }
            const float dx = h2f(u16(blk));
            for (int t = 0; t < T; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d),
                                          _mm256_cvtepi32_ps(_mm256_add_epi32(sum0[t], sum1[t])), accf[t]);
        }
        for (int t = 0; t < T; ++t) out[t][r] = 0.125f * hsum8(accf[t]);
    }
}

using Fn = void (*)(const uint8_t*, size_t, int, const void* const*, float* const*, int, int);

static void xxs_z2_1(const uint8_t* w, size_t, int, const void* const* a, float* const* o, int r0, int r1) {
    strata::ds4::gguf::xxs_zen2::selected(w, a[0], o[0], r0, r1);
}
static void xxs_z2_2(const uint8_t* w, size_t, int, const void* const* a, float* const* o, int r0, int r1) {
    strata::ds4::gguf::xxs_zen2::selected_pair(w, a, o, r0, r1);
}
static void q3_z2_1(const uint8_t* w, size_t, int, const void* const* a, float* const* o, int r0, int r1) {
    strata::ds4::gguf::q3_zen2::rows(w, a[0], o[0], r0, r1);
}
static void q3_z2_2(const uint8_t* w, size_t, int, const void* const* a, float* const* o, int r0, int r1) {
    strata::ds4::gguf::q3_pair::rows(w, a, o, r0, r1);
}

struct Case { const char* name; Fn fn; };

static void fill_weights(std::vector<uint8_t>& w, size_t bb, int d_off, std::mt19937& gen) {
    for (auto& b : w) b = (uint8_t) gen();
    for (size_t i = 0; i + bb <= w.size(); i += bb) {
        const uint16_t d = (uint16_t)((gen() & 0x83ffu) | ((7u + gen() % 9u) << 10));
        std::memcpy(&w[i + d_off], &d, 2);
    }
}

static void fill_acts(std::vector<uint8_t>& a, int nb, int nt, std::mt19937& gen, bool edge) {
    a.resize((size_t) nt * nb * Q8K_BYTES);
    for (int t = 0; t < nt; ++t) {
        for (int i = 0; i < nb; ++i) {
            uint8_t* blk = a.data() + ((size_t) t * nb + i) * Q8K_BYTES;
            for (size_t j = 0; j < Q8K_BYTES; ++j) blk[j] = (uint8_t) gen();
            const float f = (edge && i == 0 && t == 0) ? 0.0f : ((int)(gen() % 2001) - 1000) * 0.00013f;
            std::memcpy(blk, &f, 4);
            if (edge && i == 1) std::memset(blk + 4, t & 1 ? 127 : 128, 256);
            blk[4 + (i * 41 + t * 13) % 256] = 128; // -128 edge wrap
        }
    }
}

static void check_suite(const char* label, int nb, size_t bb, int d_off, int nt,
                        float (*scalar_ref)(const uint8_t*, int, const uint8_t*),
                        const std::vector<Case>& cases) {
    constexpr int R = 17, G = 4;
    const size_t rb = (size_t) nb * bb;
    std::mt19937 gen(1214 + nb * 31 + nt * 7 + (int) bb);
    std::vector<uint8_t> w(rb * R);
    fill_weights(w, bb, d_off, gen);
    std::vector<uint8_t> a;
    fill_acts(a, nb, nt, gen, true);
    std::vector<const void*> ap(nt);
    for (int t = 0; t < nt; ++t) ap[t] = a.data() + (size_t) t * nb * Q8K_BYTES;
    std::vector<std::vector<float>> ref(nt, std::vector<float>(R + 2 * G, -999.f));
    std::vector<float*> rp(nt);
    const int r0 = 3, r1 = 14;
    for (int t = 0; t < nt; ++t) {
        rp[t] = ref[t].data() + G;
        for (int r = r0; r < r1; ++r)
            ref[t][G + r] = scalar_ref(w.data() + (size_t) r * rb, nb, (const uint8_t*) ap[t]);
    }
    for (const auto& c : cases) {
        std::vector<std::vector<float>> got(nt, std::vector<float>(R + 2 * G, -999.f));
        std::vector<float*> gp(nt);
        for (int t = 0; t < nt; ++t) gp[t] = got[t].data() + G;
        c.fn(w.data(), rb, nb, ap.data(), gp.data(), r0, r1);
        for (int t = 0; t < nt; ++t) {
            if (std::memcmp(ref[t].data(), got[t].data(), got[t].size() * sizeof(float)) != 0) {
                for (size_t j = 0; j < got[t].size(); ++j) {
                    if (std::memcmp(&ref[t][j], &got[t][j], 4) != 0) {
                        std::fprintf(stderr, "MISMATCH %s %s nt=%d t=%d idx=%zu ref=%.9g got=%.9g\n",
                                     label, c.name, nt, t, j, ref[t][j], got[t][j]);
                        std::exit(1);
                    }
                }
            }
        }
    }
}

static void bench_suite(const char* label, int nb, size_t bb, int d_off, int tile, int nt,
                        int threads, int target_mb, int reps, const std::vector<Case>& cases) {
    const size_t rb = (size_t) nb * bb;
    const int min_rows = std::max(tile, (int) ((size_t) target_mb * 1024 * 1024 / rb));
    const int rows = ((min_rows + tile - 1) / tile) * tile;
    const int jobs = rows / tile;
    const size_t bytes = (size_t) rows * rb;

    std::mt19937 gen(42 + nb + (int) bb * 13);
    std::vector<uint8_t> w(bytes);
    fill_weights(w, bb, d_off, gen);
    std::vector<uint8_t> a;
    fill_acts(a, nb, nt, gen, false);
    std::vector<const void*> ap(nt);
    std::vector<std::vector<float>> out(nt, std::vector<float>(rows));
    std::vector<float*> op(nt);
    for (int t = 0; t < nt; ++t) {
        ap[t] = a.data() + (size_t) t * nb * Q8K_BYTES;
        op[t] = out[t].data();
    }

    // Inner-loop repeats for tiny warm buffers so timer resolution is crisp
    const int inner = bytes < 4 * 1024 * 1024 ? 64 : (bytes < 32 * 1024 * 1024 ? 8 : 1);
    strata::ds4::Pool pool(std::max(0, threads - 1), {}, 2000);
    auto run = [&](Fn fn) {
        for (int k = 0; k < inner; ++k) {
            if (threads == 1) {
                for (int j = 0; j < jobs; ++j) fn(w.data(), rb, nb, ap.data(), op.data(), j * tile, (j + 1) * tile);
            } else {
                pool.run(jobs, [&](int j) { fn(w.data(), rb, nb, ap.data(), op.data(), j * tile, (j + 1) * tile); });
            }
        }
    };

    // Warmup
    for (const auto& c : cases) run(c.fn);

    std::vector<std::vector<double>> times(cases.size());
    for (int r = 0; r < reps; ++r) {
        for (size_t i = 0; i < cases.size(); ++i) {
            const size_t idx = (r & 1) ? cases.size() - 1 - i : i;
            const auto t0 = std::chrono::steady_clock::now();
            run(cases[idx].fn);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            times[idx].push_back(s / inner);
        }
    }
    double base_t = 0.0;
    for (size_t i = 0; i < cases.size(); ++i) {
        std::sort(times[i].begin(), times[i].end());
        const double med = times[i][reps / 2];
        if (i == 0) base_t = med;
        const double gbs = (double) bytes * 1e-9 / med;
        std::printf("%-10s nt=%d thr=%2d %6.1fMB | %-14s %7.3f ms %6.2f GB/s (%+6.2f%%)\n",
                    label, nt, threads, bytes / (1024.0 * 1024.0),
                    cases[i].name, med * 1e3, gbs, 100.0 * (med / base_t - 1.0));
    }
}

}  // namespace

int main(int argc, char** argv) {
    int threads = argc > 1 ? std::atoi(argv[1]) : 1;
    int mb = argc > 2 ? std::atoi(argv[2]) : 256;
    int reps = argc > 3 ? std::atoi(argv[3]) : 7;

    // 0-ULP exactness checks first across all formats and nt=1..4
    check_suite("IQ2_S", E_NB, IQ2S_BB, 0, 1, ref_iq2_s, {
        {"base", iq2s_base<1, false>}, {"gather", iq2s_base<1, true>},
        {"zen17", iq2s_zen17<1, 0, false>}, {"zen17-pf", iq2s_zen17<1, 4, false>}, {"zen17-gat", iq2s_zen17<1, 0, true>}});
    check_suite("IQ2_S", E_NB, IQ2S_BB, 0, 2, ref_iq2_s, {
        {"base", iq2s_base<2, false>}, {"gather", iq2s_base<2, true>},
        {"zen17", iq2s_zen17<2, 0, false>}, {"zen17-pf", iq2s_zen17<2, 4, false>}, {"zen17-gat", iq2s_zen17<2, 0, true>}});
    check_suite("IQ2_S", E_NB, IQ2S_BB, 0, 3, ref_iq2_s, {
        {"base", iq2s_base<3, false>}, {"gather", iq2s_base<3, true>},
        {"zen17", iq2s_zen17<3, 0, false>}, {"zen17-gat", iq2s_zen17<3, 0, true>}});
    check_suite("IQ2_S", E_NB, IQ2S_BB, 0, 4, ref_iq2_s, {
        {"base", iq2s_base<4, false>}, {"gather", iq2s_base<4, true>},
        {"zen17", iq2s_zen17<4, 0, false>}, {"zen17-gat", iq2s_zen17<4, 0, true>}});

    check_suite("Q3_K", FF_NB, Q3K_BB, 108, 1, ref_q3_k, {
        {"q3k_base", q3k_base<1>}, {"q3_zen2", q3_z2_1}, {"q3k_zen17", q3k_zen17<1>}});
    check_suite("Q3_K", FF_NB, Q3K_BB, 108, 2, ref_q3_k, {
        {"q3k_base", q3k_base<2>}, {"q3_pair", q3_z2_2}, {"q3k_zen17", q3k_zen17<2>}});
    check_suite("Q3_K", FF_NB, Q3K_BB, 108, 3, ref_q3_k, {
        {"q3k_base", q3k_base<3>}, {"q3k_zen17", q3k_zen17<3>}});
    check_suite("Q3_K", FF_NB, Q3K_BB, 108, 4, ref_q3_k, {
        {"q3k_base", q3k_base<4>}, {"q3k_zen17", q3k_zen17<4>}});

    check_suite("IQ2_XS", E_NB, IQ2XS_BB, 0, 1, ref_iq2_xs, {
        {"dot_pf6_a2", iq2xs_impl<1, 6, 2>}, {"nopf_a2", iq2xs_impl<1, 0, 2>},
        {"nopf_a4", iq2xs_impl<1, 0, 4>}, {"pf6_a4", iq2xs_impl<1, 6, 4>}});
    check_suite("IQ2_XS", E_NB, IQ2XS_BB, 0, 2, ref_iq2_xs, {
        {"dot_pf6_a2", iq2xs_impl<2, 6, 2>}, {"nopf_a2", iq2xs_impl<2, 0, 2>},
        {"pf6_a4", iq2xs_impl<2, 6, 4>}});
    check_suite("IQ2_XS", E_NB, IQ2XS_BB, 0, 4, ref_iq2_xs, {
        {"dot_pf6_a2", iq2xs_impl<4, 6, 2>}, {"nopf_a2", iq2xs_impl<4, 0, 2>}});

    check_suite("IQ2_XXS", E_NB, IQ2XXS_BB, 0, 1, ref_iq2_xxs, {
        {"xxs_zen2", xxs_z2_1}, {"dot_pf6", iq2xxs_dot<1, 6>}, {"dot_nopf", iq2xxs_dot<1, 0>}});
    check_suite("IQ2_XXS", E_NB, IQ2XXS_BB, 0, 2, ref_iq2_xxs, {
        {"xxs_zen2", xxs_z2_2}, {"dot_pf6", iq2xxs_dot<2, 6>}, {"dot_nopf", iq2xxs_dot<2, 0>}});
    check_suite("IQ2_XXS", E_NB, IQ2XXS_BB, 0, 4, ref_iq2_xxs, {
        {"dot_pf6", iq2xxs_dot<4, 6>}, {"dot_nopf", iq2xxs_dot<4, 0>}});

    std::printf("ALL 0-ULP CHECKS PASSED (threads=%d, target_mb=%d, reps=%d)\n", threads, mb, reps);

    // Benchmarks
    bench_suite("IQ2_S", E_NB, IQ2S_BB, 0, GU_TILE, 1, threads, mb, reps, {
        {"base", iq2s_base<1, false>}, {"gather", iq2s_base<1, true>},
        {"zen17", iq2s_zen17<1, 0, false>}, {"zen17-pf4", iq2s_zen17<1, 4, false>}, {"zen17-gat", iq2s_zen17<1, 0, true>}});
    bench_suite("IQ2_S", E_NB, IQ2S_BB, 0, GU_TILE, 2, threads, mb, reps, {
        {"base", iq2s_base<2, false>}, {"gather", iq2s_base<2, true>},
        {"zen17", iq2s_zen17<2, 0, false>}, {"zen17-pf4", iq2s_zen17<2, 4, false>}, {"zen17-gat", iq2s_zen17<2, 0, true>}});
    bench_suite("IQ2_S", E_NB, IQ2S_BB, 0, GU_TILE, 3, threads, mb, reps, {
        {"base", iq2s_base<3, false>}, {"gather", iq2s_base<3, true>},
        {"zen17", iq2s_zen17<3, 0, false>}, {"zen17-gat", iq2s_zen17<3, 0, true>}});
    bench_suite("IQ2_S", E_NB, IQ2S_BB, 0, GU_TILE, 4, threads, mb, reps, {
        {"base", iq2s_base<4, false>}, {"gather", iq2s_base<4, true>},
        {"zen17", iq2s_zen17<4, 0, false>}, {"zen17-gat", iq2s_zen17<4, 0, true>}});
    std::printf("---\n");
    bench_suite("Q3_K", FF_NB, Q3K_BB, 108, DN_TILE, 1, threads, mb, reps, {
        {"q3k_base", q3k_base<1>}, {"q3_zen2", q3_z2_1}, {"q3k_zen17", q3k_zen17<1>}});
    bench_suite("Q3_K", FF_NB, Q3K_BB, 108, DN_TILE, 2, threads, mb, reps, {
        {"q3k_base", q3k_base<2>}, {"q3_pair", q3_z2_2}, {"q3k_zen17", q3k_zen17<2>}});
    bench_suite("Q3_K", FF_NB, Q3K_BB, 108, DN_TILE, 3, threads, mb, reps, {
        {"q3k_base", q3k_base<3>}, {"q3k_zen17", q3k_zen17<3>}});
    bench_suite("Q3_K", FF_NB, Q3K_BB, 108, DN_TILE, 4, threads, mb, reps, {
        {"q3k_base", q3k_base<4>}, {"q3k_zen17", q3k_zen17<4>}});
    std::printf("---\n");
    bench_suite("IQ2_XS", E_NB, IQ2XS_BB, 0, GU_TILE, 1, threads, mb, reps, {
        {"dot_pf6_a2", iq2xs_impl<1, 6, 2>}, {"nopf_a2", iq2xs_impl<1, 0, 2>},
        {"nopf_a4", iq2xs_impl<1, 0, 4>}, {"pf6_a4", iq2xs_impl<1, 6, 4>}});
    bench_suite("IQ2_XS", E_NB, IQ2XS_BB, 0, GU_TILE, 2, threads, mb, reps, {
        {"dot_pf6_a2", iq2xs_impl<2, 6, 2>}, {"nopf_a2", iq2xs_impl<2, 0, 2>},
        {"pf6_a4", iq2xs_impl<2, 6, 4>}});
    bench_suite("IQ2_XS", E_NB, IQ2XS_BB, 0, GU_TILE, 4, threads, mb, reps, {
        {"dot_pf6_a2", iq2xs_impl<4, 6, 2>}, {"nopf_a2", iq2xs_impl<4, 0, 2>}});
    std::printf("---\n");
    bench_suite("IQ2_XXS", E_NB, IQ2XXS_BB, 0, GU_TILE, 1, threads, mb, reps, {
        {"xxs_zen2", xxs_z2_1}, {"dot_pf6", iq2xxs_dot<1, 6>}, {"dot_nopf", iq2xxs_dot<1, 0>}});
    bench_suite("IQ2_XXS", E_NB, IQ2XXS_BB, 0, GU_TILE, 2, threads, mb, reps, {
        {"xxs_zen2", xxs_z2_2}, {"dot_pf6", iq2xxs_dot<2, 6>}, {"dot_nopf", iq2xxs_dot<2, 0>}});
    bench_suite("IQ2_XXS", E_NB, IQ2XXS_BB, 0, GU_TILE, 4, threads, mb, reps, {
        {"dot_pf6", iq2xxs_dot<4, 6>}, {"dot_nopf", iq2xxs_dot<4, 0>}});
    return 0;
}
'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cc", default=os.environ.get("CXX", "g++"))
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--mbs", default="256,1")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--emit", type=Path, help="Only write the generated C++ source to this path.")
    args = ap.parse_args()

    if args.emit:
        args.emit.write_text(CPP_SOURCE, encoding="utf-8")
        return 0

    with tempfile.TemporaryDirectory(prefix="mi50_zen17_") as td:
        src = Path(td) / "probe.cpp"
        exe = Path(td) / "probe"
        src.write_text(CPP_SOURCE, encoding="utf-8")
        cmd = [
            args.cc, "-std=c++17", "-O3",
            f"-I{ROOT / 'engine' / 'include'}",
            f"-I{ROOT / 'engine' / 'src' / 'dsv41_mi50'}",
            "-pthread",
            str(src), "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        for mb in [int(x) for x in args.mbs.split(",")]:
            for thr in [int(x) for x in args.threads.split(",")]:
                print(f"\n=== cc={args.cc} threads={thr} mb={mb} reps={args.reps} ===")
                subprocess.run([str(exe), str(thr), str(mb), str(args.reps)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
