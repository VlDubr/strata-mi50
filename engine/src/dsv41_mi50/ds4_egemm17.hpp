// Opt-in MI50 Engram projection batching (DS4_MI50_EGEMM17=1).
//
// The prompt chunk's Engram loop uses the free c.o slab for a 768-row batch:
// an FP16 x16 view followed by an FP32 (H + 1) * D kv view, both nonoverlapping.
// c.eg_x is recycled in pieces of at most 256 rows.  Eligibility is deliberately
// strict: exact model dimensions and weight shape, positive chunk state, a
// 16-byte aligned slab with enough room, and no aliasing between the slab views
// and the buffers live during the loop (eg_rows, eg_x, w16, h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::ds4 {

struct Engram17View {
    int rows = 0;
    int piece = 0;
    int group = 0;
    uint16_t* x16 = nullptr;
    float* kv = nullptr;
};

inline bool egemm17_enabled() {
    const char* v = std::getenv("DS4_MI50_EGEMM17");
    return v != nullptr && !std::strcmp(v, "1");
}

inline bool egemm17_overlap(const void* a, size_t na, const void* b, size_t nb) {
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    if (na > UINTPTR_MAX - a0 || nb > UINTPTR_MAX - b0) return true;
    return a0 < b0 + nb && b0 < a0 + na;
}

template <class C>
inline bool egemm17_plan(const C& c, int hc, int dim, int cols, int ehd, int weight_n, int weight_k, int T,
                         Engram17View& out) {
    constexpr int kRows = 768;
    constexpr int kPiece = 256;
    constexpr int kGroup = 256;
    out = Engram17View{};
    if (!egemm17_enabled()) return false;
    if (hc != 4 || dim != 5120 || cols != 24 || ehd != 256) return false;
    const size_t width = (size_t) cols * (size_t) ehd;
    const size_t outw = (size_t) (hc + 1) * (size_t) dim;
    if (weight_k != (int) width || weight_n != (int) outw) return false;
    if (T <= 0 || c.C <= 0 || T > c.C) return false;
    if (c.A <= 0 || c.HQ <= 0) return false;
    if (c.o == nullptr || c.eg_rows == nullptr || c.eg_x == nullptr || c.w16 == nullptr || c.h == nullptr)
        return false;
    // gemm() reconstructs whole 128-column blocks into c.w16.
    const size_t w16_elems = c.w16_elems;
    if (w16_elems < (size_t) 128 * width || w16_elems > SIZE_MAX / sizeof(uint16_t)) return false;
    if ((reinterpret_cast<uintptr_t>(c.o) & 15u) != 0) return false;

    const size_t x16_bytes = (size_t) kRows * width * sizeof(uint16_t);
    const size_t kv_bytes = (size_t) kRows * outw * sizeof(float);
    if (x16_bytes % sizeof(float) != 0) return false;
    const size_t need_bytes = x16_bytes + kv_bytes;
    if ((size_t) c.A > SIZE_MAX / (size_t) c.HQ) return false;
    const size_t slab_floats = (size_t) c.A * (size_t) c.HQ;
    if (slab_floats > SIZE_MAX / sizeof(float)) return false;
    const size_t slab_bytes = slab_floats * sizeof(float);
    if (need_bytes > slab_bytes) return false;

    const size_t per = (size_t) cols * (size_t) (ehd + ehd / 32);
    if ((size_t) T > SIZE_MAX / per) return false;
    const size_t rows_bytes = (size_t) T * per;
    if ((size_t) kPiece > SIZE_MAX / width / sizeof(float)) return false;
    const size_t egx_bytes = (size_t) kPiece * width * sizeof(float);
    const size_t w16_bytes = w16_elems * sizeof(uint16_t);
    if ((size_t) T > SIZE_MAX / (size_t) hc) return false;
    if ((size_t) T * (size_t) hc > SIZE_MAX / (size_t) dim) return false;
    if ((size_t) T * (size_t) hc * (size_t) dim > SIZE_MAX / sizeof(float)) return false;
    const size_t h_bytes = (size_t) T * (size_t) hc * (size_t) dim * sizeof(float);

    const void* const slab = c.o;
    if (egemm17_overlap(slab, slab_bytes, c.eg_rows, rows_bytes) ||
        egemm17_overlap(slab, slab_bytes, c.eg_x, egx_bytes) ||
        egemm17_overlap(slab, slab_bytes, c.w16, w16_bytes) ||
        egemm17_overlap(slab, slab_bytes, c.h, h_bytes) ||
        egemm17_overlap(c.eg_rows, rows_bytes, c.eg_x, egx_bytes) ||
        egemm17_overlap(c.eg_rows, rows_bytes, c.w16, w16_bytes) ||
        egemm17_overlap(c.eg_rows, rows_bytes, c.h, h_bytes) ||
        egemm17_overlap(c.eg_x, egx_bytes, c.w16, w16_bytes) ||
        egemm17_overlap(c.eg_x, egx_bytes, c.h, h_bytes) ||
        egemm17_overlap(c.w16, w16_bytes, c.h, h_bytes))
        return false;

    out.rows = kRows;
    out.piece = kPiece;
    out.group = kGroup;
    out.x16 = reinterpret_cast<uint16_t*>(c.o);
    out.kv = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(c.o) + x16_bytes);
    return true;
}

}  // namespace strata::ds4
