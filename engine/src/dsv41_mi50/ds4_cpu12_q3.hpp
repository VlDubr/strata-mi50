// AVX2 two-token Q3_K down projection for the 2304-wide MI50 pack.
#pragma once

#include "ds4_q3_zen2.hpp"

namespace strata::ds4::gguf::q3_pair {

#define DS4_PAIR_AVX2 __attribute__((target("avx2,fma,f16c")))

using q3_zen2::blocks;
using q3_zen2::row_bytes;

// Pack the two Q8_K activations together in the order each tile consumes
// them. The 4 * (a + b) offset centers the unsigned codes on zero after
// maddubs, so the signed activation -128 works without a special case.
struct Group {
    __m256i q[2], offset[2];
};

template<int g>
DS4_PAIR_AVX2 inline void add(__m256i lo, __m256i high, __m256i sc, const Group& a, __m256i (&dot)[2]) {
    constexpr int shift = 2 * (g % 4);
    constexpr int j = 4 * (g % 4);
    const __m256i sel = _mm256_set_m128i(_mm_set1_epi16((j + 2) | ((j + 3) << 8)),
                                         _mm_set1_epi16(j | ((j + 1) << 8)));
    const __m256i low = _mm256_and_si256(_mm256_srli_epi16(lo, shift), _mm256_set1_epi8(3));
    if constexpr (g >= 2) high = _mm256_srli_epi16(high, g - 2);
    else high = _mm256_slli_epi16(high, 2 - g);
    const __m256i q = _mm256_or_si256(low, _mm256_and_si256(high, _mm256_set1_epi8(4)));
    const __m256i scale = _mm256_shuffle_epi8(sc, sel);
    for (int t = 0; t < 2; ++t) {
        const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(q, a.q[t]), a.offset[t]);
        dot[t] = _mm256_add_epi32(dot[t], _mm256_madd_epi16(p, scale));
    }
}

template<int base>
DS4_PAIR_AVX2 inline void half(const uint8_t* b, __m256i high, __m256i sc, const Group* a, __m256i (&dot)[2]) {
    const __m256i lo = _mm256_loadu_si256((const __m256i*) (b + 32 + 8 * base));
    add<base + 0>(lo, high, sc, a[base + 0], dot);
    add<base + 1>(lo, high, sc, a[base + 1], dot);
    add<base + 2>(lo, high, sc, a[base + 2], dot);
    add<base + 3>(lo, high, sc, a[base + 3], dot);
}

DS4_PAIR_AVX2 inline void rows(const uint8_t* weights, const void* const* act, float* const* out, int r0, int r1) {
    Group packed[blocks][8];
    float scale[blocks][2];
    for (int i = 0; i < blocks; ++i) {
        for (int t = 0; t < 2; ++t) {
            const auto* src = static_cast<const uint8_t*>(act[t]) + i * 292;
            std::memcpy(&scale[i][t], src, sizeof(float));
            for (int j = 0; j < 8; ++j) {
                auto& a = packed[i][j];
                a.q[t] = _mm256_loadu_si256((const __m256i*) (src + 4 + 32 * j));
                a.offset[t] = _mm256_maddubs_epi16(_mm256_set1_epi8(4), a.q[t]);
            }
        }
    }
    for (int r = r0; r < r1; ++r) {
        __m256 sum[2] = {};
        const uint8_t* row = weights + (size_t) r * row_bytes;
        for (int i = 0; i < blocks; ++i) {
            const uint8_t* b = row + i * 110;
            const __m256i high = _mm256_loadu_si256((const __m256i*) b);
            const __m256i sc = q3_zen2::unpack_scales(b);
            __m256i dot[2] = {};
            half<0>(b, high, _mm256_permute4x64_epi64(sc, 0x44), packed[i], dot);
            half<4>(b, high, _mm256_permute4x64_epi64(sc, 0xee), packed[i], dot);
            uint16_t dw;
            std::memcpy(&dw, b + 108, sizeof dw);
            for (int t = 0; t < 2; ++t) {
                const __m256 d = _mm256_set1_ps(_cvtsh_ss(dw) * scale[i][t]);
                sum[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot[t]), sum[t]);
            }
        }
        // Keep ggml's eight partials, FMA order and horizontal reduction.
        for (int t = 0; t < 2; ++t) {
            __m128 s = _mm_add_ps(_mm256_extractf128_ps(sum[t], 1), _mm256_castps256_ps128(sum[t]));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            out[t][r] = _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
        }
    }
}

#undef DS4_PAIR_AVX2
}  // namespace strata::ds4::gguf::q3_pair
