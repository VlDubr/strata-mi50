// Q3_K down projection for the 2304-wide MI50 pack. The activation is
// shared by a worker's entire row tile. Keep all helpers ISA-local so a
// portable build can still run the generic dispatcher without AVX2.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace strata::ds4::gguf::q3_zen2 {

#define DS4_Q3_AVX2 __attribute__((target("avx2,fma,f16c")))

constexpr int blocks = 2304 / 256;
constexpr size_t row_bytes = blocks * 110;

struct Activation {
    __m256i q[8];
    __m256i offset[8];
};

// Each Q3 weight is (low2 | high1 << 2) - 4. Subtract four times the
// activation pair sum after maddubs. Signed Q8 values including -128
// are safe, since even the unsigned intermediate is at most 2*7*128.
template <int group> DS4_Q3_AVX2 inline __m256i partial(__m256i lo, __m256i high, __m256i sc,
                                                        const Activation& a) {
    constexpr int shift = 2 * (group % 4);
    constexpr int idx = 4 * (group % 4);
    const __m256i sel = _mm256_set_m128i(_mm_set1_epi16((idx + 2) | ((idx + 3) << 8)),
                                         _mm_set1_epi16(idx | ((idx + 1) << 8)));
    const __m256i bits = _mm256_and_si256(_mm256_srli_epi16(lo, shift), _mm256_set1_epi8(3));
    if constexpr (group >= 2) high = _mm256_srli_epi16(high, group - 2);
    else high = _mm256_slli_epi16(high, 2 - group);
    const __m256i u = _mm256_or_si256(bits, _mm256_and_si256(high, _mm256_set1_epi8(4)));
    const __m256i pairs = _mm256_sub_epi16(_mm256_maddubs_epi16(u, a.q[group]), a.offset[group]);
    return _mm256_madd_epi16(_mm256_shuffle_epi8(sc, sel), pairs);
}

template <int base> DS4_Q3_AVX2 inline __m256i half_dot(const uint8_t* b, __m256i high, __m256i sc,
                                                        const Activation& a) {
    const __m256i lo = _mm256_loadu_si256((const __m256i*) (b + 32 + 8 * base));
    const __m256i a0 = partial<base + 0>(lo, high, sc, a), a1 = partial<base + 1>(lo, high, sc, a);
    const __m256i a2 = partial<base + 2>(lo, high, sc, a), a3 = partial<base + 3>(lo, high, sc, a);
    return _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
}

// The low nibbles of all 16 scales occupy bytes 96..103. Each byte
// in 104..107 supplies four high pairs, one per dword in the result.
DS4_Q3_AVX2 inline __m256i unpack_scales(const uint8_t* b) {
    const __m128i low = _mm_loadl_epi64((const __m128i*) (b + 96));
    const __m128i nibbles = _mm_unpacklo_epi64(low, _mm_srli_epi16(low, 4));
    int top;
    std::memcpy(&top, b + 104, sizeof top);
    const __m128i pairs = _mm_srlv_epi32(_mm_set1_epi32(top), _mm_setr_epi32(0, 2, 4, 6));
    const __m128i sc = _mm_or_si128(_mm_and_si128(nibbles, _mm_set1_epi8(15)),
                                    _mm_slli_epi16(_mm_and_si128(pairs, _mm_set1_epi8(3)), 4));
    return _mm256_cvtepi8_epi16(_mm_sub_epi8(sc, _mm_set1_epi8(32)));
}

DS4_Q3_AVX2 inline void rows(const uint8_t* weights, const void* act, float* out, int r0, int r1) {
    Activation packed[blocks];
    float scale[blocks];
    for (int i = 0; i < blocks; ++i) {
        const auto* src = static_cast<const uint8_t*>(act) + i * 292; // Q8_K d, qs[256], bsums[16]
        std::memcpy(&scale[i], src, sizeof(float));
        for (int j = 0; j < 8; ++j) {
            packed[i].q[j] = _mm256_loadu_si256((const __m256i*) (src + 4 + 32 * j));
            packed[i].offset[j] = _mm256_maddubs_epi16(_mm256_set1_epi8(4), packed[i].q[j]);
        }
    }
    for (int r = r0; r < r1; ++r) {
        __m256 sum = _mm256_setzero_ps();
        const uint8_t* row = weights + (size_t) r * row_bytes;
        for (int i = 0; i < blocks; ++i) {
            const uint8_t* b = row + i * 110;
            const __m256i high = _mm256_loadu_si256((const __m256i*) b);
            const __m256i sc = unpack_scales(b);
            const __m256i x = half_dot<0>(b, high, _mm256_permute4x64_epi64(sc, 0x44), packed[i]);
            const __m256i y = half_dot<4>(b, high, _mm256_permute4x64_epi64(sc, 0xee), packed[i]);
            uint16_t dw;
            std::memcpy(&dw, b + 108, sizeof dw);
            // Same eight partial sums, block order and FMA rounding as ggml.
            const __m256 d = _mm256_set1_ps(_cvtsh_ss(dw) * scale[i]);
            sum = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_add_epi32(x, y)), sum);
        }
        __m128 s = _mm_add_ps(_mm256_extractf128_ps(sum, 1), _mm256_castps256_ps128(sum));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        out[r] = _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
    }
}

#undef DS4_Q3_AVX2
}  // namespace strata::ds4::gguf::q3_zen2
