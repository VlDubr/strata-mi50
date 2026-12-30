// Compare the sparse and dense MoE reductions, including overlapping picks and untouched -0 bits.
#include "../../src/dsv41_mi50/ds4_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::ds4;

static void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "GPU error: %s\n", cudaGetErrorString(status));
    std::exit(2);
}

template <typename V> static V* upload(const std::vector<V>& src) {
    V* dst = nullptr;
    check(cudaMalloc(&dst, src.size() * sizeof(V)));
    check(cudaMemcpy(dst, src.data(), src.size() * sizeof(V), cudaMemcpyHostToDevice));
    return dst;
}

static bool run(int T, int k, int dim, int r0, int count) {
    const int r1 = r0 + count;
    std::mt19937 rng(173u + count);
    std::vector<int> perm(T * k), pos(T * kPicks, -1), row_tok(T * k);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    // Force several picks of one token into the set in reverse order, including both boundaries.
    const int hits = std::min(k, count);
    for (int i = 0; i < hits; ++i) {
        const int row = i == 0 ? r1 - 1 : r0 + hits - 1 - i;
        std::iter_swap(perm.begin() + (T / 2) * k + i, std::find(perm.begin(), perm.end(), row));
    }
    std::vector<float> w(T * kPicks, std::nanf("")), y((size_t) std::max(count, 1) * dim);
    std::vector<float> ref((size_t) T * dim, -0.0f), got = ref;
    auto value = [&] { return ((int) (rng() % 2001) - 1000) * 0.001f; };
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < k; ++i) {
            const int r = perm[t * k + i];
            pos[t * kPicks + i] = r;
            row_tok[r] = t;
            w[t * kPicks + i] = value();
        }
    for (float& v : y) v = value();
    for (size_t j = 1; j < ref.size(); j += 2) ref[j] = value();
    if (hits >= 3) {   // Pick order yields 1. Sorted order loses it to cancellation.
        for (int i = 0; i < hits; ++i) {
            const int p = (T / 2) * kPicks + i;
            w[p] = 1.0f;
            y[(size_t) (pos[p] - r0) * dim] = i == 0 ? 1e20f : i == 1 ? -1e20f : i == 2 ? 1.0f : 0.0f;
        }
    }
    int *dp = upload(pos), *dt = upload(row_tok);
    float *dw = upload(w), *dy = upload(y), *dr = upload(ref), *dg = upload(ref);
    moe_combine(dr, dy, dp, dw, T, k, r0, r1, dim, 0);
    moe_combine_sparse(dg, dy, dp, dt, dw, T, k, r0, r1, dim, 0);
    check(cudaGetLastError());
    check(cudaMemcpy(ref.data(), dr, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(got.data(), dg, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaFree(dp));
    check(cudaFree(dt));
    check(cudaFree(dw));
    check(cudaFree(dy));
    check(cudaFree(dr));
    check(cudaFree(dg));
    const bool ok = std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0 &&
                    (hits < 3 || got[(size_t) (T / 2) * dim] == 1.0f);
    std::printf("T=%d k=%d dim=%d rows=[%d,%d) %s\n", T, k, dim, r0, r1, ok ? "bit-identical" : "FAIL");
    return ok;
}

int main() {
    bool ok = run(17, 5, 257, 21, 0);
    ok &= run(17, 1, 257, 16, 1);
    ok &= run(37, 5, 513, 7, 3);
    ok &= run(681, 5, 5120, 1307, 32);
    ok &= run(127, 6, 259, 1, 57);
    ok &= run(19, kPicks, 129, 0, 19 * kPicks);
    ok &= run(8193, kPicks, 1, 0, 8193 * kPicks);   // exceeds grid.y and uses the dense fallback
    return ok ? 0 : 1;
}
