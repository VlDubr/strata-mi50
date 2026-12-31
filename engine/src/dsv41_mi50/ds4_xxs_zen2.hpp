// AVX2 IQ2_XXS gate/up rows of the 5120-wide MI50 pack.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#ifndef GGML_COMMON_IMPL
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#undef GGML_COMMON_IMPL_CPP
#endif

namespace strata::ds4::gguf::xxs_zen2 {

#define DS4_XXS_AVX2 __attribute__((target("avx2,fma,f16c")))

constexpr int blocks = 5120 / 256;
constexpr size_t row_bytes = blocks * 66;

template<int mode>
DS4_XXS_AVX2 inline __m256i grid(const uint8_t* p) {
    if constexpr (mode == 1) {
        int packed;
        std::memcpy(&packed, p, sizeof packed);
        const __m128i idx = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(packed));
        return _mm256_i32gather_epi64((const long long*) iq2xxs_grid, idx, 8);
    }
    if constexpr (mode == 3)
        return _mm256_set_epi64x(iq2xxs_grid[p[3]], iq2xxs_grid[p[2]], iq2xxs_grid[p[1]], iq2xxs_grid[p[0]]);
    const auto* table = iq2xxs_grid;
    const __m128d a = _mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64((const __m128i*) (table + p[0]))),
                                   (const double*) (table + p[1]));
    const __m128d b = _mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64((const __m128i*) (table + p[2]))),
                                   (const double*) (table + p[3]));
    return _mm256_castpd_si256(_mm256_set_m128d(b, a));
}

// The four 7-bit signs in each word become four bytes. The blend
// leaves two spare bits in the low word. Both drop out of the masks.
DS4_XXS_AVX2 inline __m256i signs(__m256i w) {
    const __m256i v = _mm256_blend_epi16(w, _mm256_slli_epi32(w, 2), 0xaa);
    const __m256i sg = _mm256_or_si256(_mm256_and_si256(v, _mm256_set1_epi16(127)),
                                       _mm256_and_si256(_mm256_slli_epi16(v, 1), _mm256_set1_epi16(0x7f00)));
    const __m256i parity = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0,-128,-128,0,-128,0,0,-128,-128,0,0,-128,0,-128,-128,0));
    const __m256i nibble = _mm256_and_si256(_mm256_xor_si256(sg, _mm256_srli_epi16(sg, 4)), _mm256_set1_epi8(15));
    const __m256i bits = _mm256_or_si256(sg, _mm256_shuffle_epi8(parity, nibble));
    // Two sign bytes in each half, in the same order as the scale nibbles.
    const __m256i sh = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15));
    return _mm256_permute4x64_epi64(_mm256_shuffle_epi8(bits, sh), 0xd8);
}

template<int chunk>
DS4_XXS_AVX2 inline __m256i chunk_signs(__m256i masks) {
    constexpr int pos = (chunk & 1) + ((chunk & 4) >> 1) + ((chunk & 2) << 1);
    const __m256i ctrl = _mm256_set_epi64x((2*pos+1)*0x101010101010101LL, 2*pos*0x101010101010101LL,
                                            (2*pos+1)*0x101010101010101LL, 2*pos*0x101010101010101LL);
    const __m256i s = _mm256_shuffle_epi8(masks, ctrl);
    return _mm256_add_epi8(_mm256_and_si256(s, _mm256_set1_epi64x(0x8040201008040201ULL)), _mm256_set1_epi8(127));
}

template<int chunk>
DS4_XXS_AVX2 inline __m256i chunk_scale(__m256i scales) {
    constexpr int pos = (chunk & 1) + ((chunk & 4) >> 1);
    return _mm256_shuffle_epi32(scales, pos * 0x55);
}

template<int mode, int chunk>
DS4_XXS_AVX2 inline __m256i dot(const uint8_t* src, const uint8_t* act, __m256i masks, __m256i scales) {
    const __m256i sg = chunk_signs<chunk>(masks);
    const __m256i q = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (act + 32*chunk)), sg);
    const __m256i g = grid<mode == 2 ? (chunk & 1) : mode>(src + 8*chunk);
    const __m256i sc = chunk_scale<chunk>(scales);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(g, q), sc);
}

DS4_XXS_AVX2 inline float reduce(__m256 sum) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(sum, 1), _mm256_castps256_ps128(sum));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return 0.125f * _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

template<int mode, int prefetch = 0>
DS4_XXS_AVX2 inline void rows(const uint8_t* weights, const void* act, float* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = weights + (size_t) r * row_bytes;
        __m256 sum = _mm256_setzero_ps();
        for (int j = 0; j < blocks; ++j) {
            const uint8_t* src = row + 66*j + 2;
            if constexpr (prefetch > 0) {
                if (r + 1 < r1 || j + prefetch < blocks) _mm_prefetch((const char*) (src + 66*prefetch), _MM_HINT_T0);
            }
            const auto* a = (const uint8_t*) act + 292*j;
            const __m256 x = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*) src));
            const __m256 y = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*) (src + 32)));
            const __m256i w = _mm256_castps_si256(_mm256_shuffle_ps(x, y, 0xdd));
            const __m256i mask = signs(w);
            const __m256i scale = _mm256_or_si256(_mm256_srli_epi32(w, 27), _mm256_set1_epi32(1));
            const __m256i sc = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(scale, 0xa0), 0xa0);
            const __m256i s0 = _mm256_permute2x128_si256(sc, sc, 0);
            const __m256i s1 = _mm256_permute2x128_si256(sc, sc, 0x11);
            const __m256i p0 = _mm256_add_epi32(dot<mode,0>(src,a+4,mask,s0), dot<mode,1>(src,a+4,mask,s0));
            const __m256i p1 = _mm256_add_epi32(dot<mode,2>(src,a+4,mask,s1), dot<mode,3>(src,a+4,mask,s1));
            const __m256i p2 = _mm256_add_epi32(dot<mode,4>(src,a+4,mask,s0), dot<mode,5>(src,a+4,mask,s0));
            const __m256i p3 = _mm256_add_epi32(dot<mode,6>(src,a+4,mask,s1), dot<mode,7>(src,a+4,mask,s1));
            const __m256i p = _mm256_add_epi32(_mm256_add_epi32(p0,p1), _mm256_add_epi32(p2,p3));
            float d;
            uint16_t h;
            std::memcpy(&d,a,sizeof d);
            std::memcpy(&h,src-2,sizeof h);
            sum = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(h)*d), _mm256_cvtepi32_ps(p), sum);
        }
        out[r] = reduce(sum);
    }
}

DS4_XXS_AVX2 inline void selected(const uint8_t* weights, const void* act, float* out, int r0, int r1) {
    rows<0>(weights, act, out, r0, r1);
}

// Two tokens routed to the same expert share the table reads, sign masks
// and scales. Keep only the running integer totals live across chunks.
template<int chunk>
DS4_XXS_AVX2 inline void pair_dot(const uint8_t* src, const uint8_t* a, const uint8_t* b,
                                  __m256i masks, __m256i scales, __m256i& pa, __m256i& pb) {
    const __m256i sg = chunk_signs<chunk>(masks);
    const __m256i g = grid<0>(src + 8*chunk);
    const __m256i sc = chunk_scale<chunk>(scales);
    const __m256i qa = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (a + 32*chunk)), sg);
    const __m256i qb = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (b + 32*chunk)), sg);
    pa = _mm256_add_epi32(pa, _mm256_madd_epi16(_mm256_maddubs_epi16(g, qa), sc));
    pb = _mm256_add_epi32(pb, _mm256_madd_epi16(_mm256_maddubs_epi16(g, qb), sc));
}

DS4_XXS_AVX2 inline void selected_pair(const uint8_t* weights, const void* const* act,
                                       float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = weights + (size_t) r * row_bytes;
        __m256 sum_a = _mm256_setzero_ps(), sum_b = _mm256_setzero_ps();
        for (int j = 0; j < blocks; ++j) {
            const uint8_t* src = row + 66*j + 2;
            const auto* a = (const uint8_t*) act[0] + 292*j;
            const auto* b = (const uint8_t*) act[1] + 292*j;
            const __m256 x = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*) src));
            const __m256 y = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*) (src + 32)));
            const __m256i w = _mm256_castps_si256(_mm256_shuffle_ps(x, y, 0xdd));
            const __m256i mask = signs(w);
            const __m256i scale = _mm256_or_si256(_mm256_srli_epi32(w, 27), _mm256_set1_epi32(1));
            const __m256i sc = _mm256_shufflelo_epi16(_mm256_shufflehi_epi16(scale, 0xa0), 0xa0);
            const __m256i s0 = _mm256_permute2x128_si256(sc, sc, 0);
            const __m256i s1 = _mm256_permute2x128_si256(sc, sc, 0x11);
            __m256i pa = _mm256_setzero_si256(), pb = _mm256_setzero_si256();
            pair_dot<0>(src, a+4, b+4, mask, s0, pa, pb);
            pair_dot<1>(src, a+4, b+4, mask, s0, pa, pb);
            pair_dot<2>(src, a+4, b+4, mask, s1, pa, pb);
            pair_dot<3>(src, a+4, b+4, mask, s1, pa, pb);
            pair_dot<4>(src, a+4, b+4, mask, s0, pa, pb);
            pair_dot<5>(src, a+4, b+4, mask, s0, pa, pb);
            pair_dot<6>(src, a+4, b+4, mask, s1, pa, pb);
            pair_dot<7>(src, a+4, b+4, mask, s1, pa, pb);
            float da, db;
            uint16_t h;
            std::memcpy(&da, a, sizeof da);
            std::memcpy(&db, b, sizeof db);
            std::memcpy(&h, src-2, sizeof h);
            const float dx = _cvtsh_ss(h);
            sum_a = _mm256_fmadd_ps(_mm256_set1_ps(dx*da), _mm256_cvtepi32_ps(pa), sum_a);
            sum_b = _mm256_fmadd_ps(_mm256_set1_ps(dx*db), _mm256_cvtepi32_ps(pb), sum_b);
        }
        out[0][r] = reduce(sum_a);
        out[1][r] = reduce(sum_b);
    }
}

#undef DS4_XXS_AVX2
}  // namespace strata::ds4::gguf::xxs_zen2
