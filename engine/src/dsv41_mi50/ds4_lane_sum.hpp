// Host side of the MI50 response ring. Keep expert slots in routing
// order, but finish each element in registers before touching mapped RAM.
#pragma once

#include <cstddef>
#include <cstdlib>

namespace strata::ds4::lane_sum {

#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906) && \
    defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(__FAST_MATH__)

constexpr int dim = 5120, max_tokens = 16, max_picks = 8;

struct Sources {
    const float* y[max_picks];
    float weight[max_picks];
};

// Use the same expression as serve_lane, including the initial +0.0f
// (a literal product could leave -0). Target AVX2, without adding FMA
// support or changing the translation unit's contraction policy.
template<int N>
__attribute__((target("avx2"))) inline void fixed(float* __restrict dst, const Sources& src) {
    for (int i = 0; i < dim; ++i) {
        float sum = 0.0f;
#if defined(__clang__)
#pragma unroll
#else
#pragma GCC unroll 8
#endif
        for (int j = 0; j < N; ++j) sum += src.weight[j] * src.y[j][i];
        dst[i] = sum;
    }
}

template<class Response>
__attribute__((target("avx2"))) inline bool apply(Response& response, int tokens, int n,
                                                  const int* token, const float* weight, const float* y) {
    int slots[max_tokens][max_picks], count[max_tokens] = {};
    for (int i = 0; i < n; ++i) {
        const int t = token[i];
        if ((unsigned) t >= (unsigned) tokens || count[t] == max_picks) return false;
        slots[t][count[t]++] = i;
    }
    for (int t = 0; t < tokens; ++t) {
        if (!count[t]) continue;
        Sources src;
        for (int j = 0; j < count[t]; ++j) {
            const int sl = slots[t][j];
            src.y[j] = y + (size_t) sl * dim;
            src.weight[j] = weight[sl];
        }
        float* dst = response.part[t];
        switch (count[t]) {
            case 1: fixed<1>(dst, src); break;
            case 2: fixed<2>(dst, src); break;
            case 3: fixed<3>(dst, src); break;
            case 4: fixed<4>(dst, src); break;
            case 5: fixed<5>(dst, src); break;
            case 6: fixed<6>(dst, src); break;
            case 7: fixed<7>(dst, src); break;
            case 8: fixed<8>(dst, src); break;
        }
        response.cpu[t] = 1;
    }
    return true;
}

template<class Response>
inline bool try_apply(Response& response, int tokens, int width, int n,
                      const int* token, const float* weight, const float* y) {
    static const bool enabled = [] {
        const char* v = std::getenv("DS4_MI50_LANE_SUM");
        return v && v[0] == '1' && !v[1] && __builtin_cpu_supports("avx2");
    }();
    if (!enabled || width != dim || (unsigned) tokens > max_tokens || tokens < 1 ||
        n < 1 || n > tokens * max_picks) return false;
    return apply(response, tokens, n, token, weight, y);
}

#else
template<class Response>
inline bool try_apply(Response&, int, int, int, const int*, const float*, const float*) {
    return false;
}
#endif

}  // namespace strata::ds4::lane_sum
