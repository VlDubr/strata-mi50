// The index finishes before the attention projections on the same stream.
// During that interval the Q/O slabs are free. Use one for scores, one for
// index queries, and the original score allocation for candidate block maxima.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::ds4 {
struct IndexSlab {
    int rows;
    long long pitch;
    float *query, *score, *blocks;
};

template<class C>
IndexSlab index_slab(const C& c, bool wide, int count, int64_t max_ctx, int64_t start, int ratio,
                     int heads, int dim, bool shortlist, bool source, int blocks, int block, size_t bm_stride) {
    const long long normal = max_ctx > 0 && max_ctx <= INT64_MAX - 64 ? max_ctx + 64 : 0;
    IndexSlab base{c.AI, normal, c.iq, c.scores, c.bm};
    if (!wide || normal == 0 || count <= 0 || count <= c.AI || start < 32768 || max_ctx > 262144 || start > max_ctx - count ||
        (ratio != 1 && ratio != 2) || heads != 32 || dim != 128 || c.AI != 32 || c.A <= 0 || c.HQ <= 0)
        return base;
    int64_t keys = (start + count) / ratio;
    if (shortlist) {
        const int64_t limit = (int64_t) blocks * block;
        // A slab that straddles the transition must keep the original
        // per-row choice between all keys and a candidate list.
        if (source || blocks <= 0 || block <= 0 || start / ratio <= limit) return base;
        keys = limit;
    }
    const size_t words = (size_t) c.A * c.HQ;
    const size_t pitch = ((size_t) keys + 63) & ~size_t(63);
    size_t rows = std::min({size_t(256), words / pitch, words / ((size_t) heads * dim)});
    if (source) {
        if (bm_stride == 0) return base;
        rows = std::min(rows, (size_t) c.AI * (size_t) base.pitch / bm_stride);
    }
    // Preserve all projection boundaries, including the final partial GEMM.
    rows -= rows % c.AI;
    if (rows <= (size_t) c.AI) return base;
    return {(int) rows, (long long) pitch, c.o, c.q, c.scores};
}
} // namespace strata::ds4
