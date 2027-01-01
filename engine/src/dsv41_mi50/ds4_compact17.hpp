// Opt-in MI50 compact17 prompt workspace planner (DS4_MI50_COMPACT17=1).
//
// Targets larger cold prompt chunks (3072 / 3584 / 3840 / 4096 rows) on the
// 4x32 GiB gfx906 layout without stealing VRAM experts.  The original 768-row
// Chunk::own allocation is preserved untouched before expert placement, and
// compact17 repacks all prompt scratch buffers across (own, extra) using
// provably disjoint stream-ordered phase lifetimes on d.st:
//
//   Block H     : h                                         (always live)
//   Block A     : [ q | ext ]
//     EMB       :   emb                                     (<= q)
//     EG        :   eg_rows | eg_x | eg_x16 | eg_kv         (<= q; disjoint from o, w16, h for EGEMM17 & fallback)
//     ATTN_PROJ :   x (in q), ext live
//     IX / ATTN :   q, ext live (wide index_slab scores in q)
//     OUT       :   o16 | oa | oa16 (<= q), ext live
//     SHARED    :   x | glog (<= q; ext dead)
//     ROUTED    :   x | h16  (<= q + ext; glog & ext dead)
//   Block B     : [ o | w16 | qr16 ]
//     EG        :   o (EGEMM17 x16+kv slab), w16 live
//     ATTN_PROJ :   x16 | qr | kvr | cgr | lat16 | ikr (<= o), w16 & qr16 live
//     IX        :   o (wide index_slab query), w16 & qr16 live
//     ATTN/OUT  :   o, w16 & qr16 live
//     SHARED    :   x16 | sh16 (<= o), w16 live (qr16 dead)
//     ROUTED    :   x16 | y (<= o + w16 + qr16; w16 & qr16 dead)
//     WARM      :   x16[0..160 KiB), y[0..16 KiB) (< o), w16[0..2.5 MiB) (>= o)
//   Block C     : [ acc ]
//     PROJ / IX :   iq | scores | bm | ckr | latent | iw    (<= acc)
//     ATTN/OUT  :   acc
//     SHARED    :   sg | su (<= acc; both dead before s2 writes acc from sh16)
//     S2/ROUTED :   acc
//   Block Topk  : topk                                      (always live)
//   Block Cand  : cand (dedicated when needed; else valid non-dereferenced alias in q)
//   Block Small : bounds | mix | a_pre/post/comb | f_pre/post/comb | pre | ridx/rw/row_tok/pos
//
// An exact 7-block subset sum maximizes occupancy of Chunk::own and minimizes
// the post-placement allocation. Views use 256-byte alignment and preserve
// 16-bit Light16Map bounds (rows * picks <= 65536), EGEMM17 slab disjointness,
// wide index_slab, and concurrent SIDE17 pause/decode.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::ds4 {

constexpr size_t kCompact17BaseFloor = size_t(384) << 20;
constexpr size_t kCompact17VisionHandleMargin = size_t(32) << 20;
constexpr size_t kCompact17VisionArenaPad = 4096;
constexpr size_t kCompact17LightMapMax = 65536;
constexpr size_t kCompact17WarmYBytes = size_t(16) * 256 * sizeof(float);

inline bool compact17_enabled() {
    const char* v = std::getenv("DS4_MI50_COMPACT17");
    return v != nullptr && !std::strcmp(v, "1");
}

inline bool compact17_align256(size_t n, size_t& out) {
    if (n > SIZE_MAX - 255) return false;
    out = (n + 255) & ~size_t(255);
    return true;
}

inline bool compact17_add(size_t a, size_t b, size_t& out) {
    if (b > SIZE_MAX - a) return false;
    out = a + b;
    return true;
}

inline bool compact17_mul(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}

inline bool compact17_bytes(size_t elems, size_t elem_size, size_t& out) {
    size_t raw = 0;
    return compact17_mul(elems, elem_size, raw) && compact17_align256(raw, out);
}

struct Compact17Geom {
    int C = 0;
    int dim = 0, hc = 0, hd = 0;
    int q_lora = 0, o_lora = 0;
    int ix_heads = 0, ix_hd = 0, win = 0;
    int A = 0, AI = 0, HQ = 0, OG = 0, FF = 0;
    size_t w16_elems = 0;
    size_t max_context = 0;
    size_t topk_stride = 0, cand_stride = 0, bm_stride = 0;
    int eg_ngram = 0, eg_heads = 0, eg_hd = 0;
    int picks = 8;
    int h16_pad = 0;
    bool has_first = false;
    bool has_eg = false;
    bool need_cand = true;
};

struct Compact17Plan {
    enum Block : int {
        kBlockH = 0,
        kBlockA = 1,
        kBlockB = 2,
        kBlockC = 3,
        kBlockTopk = 4,
        kBlockCand = 5,
        kBlockSmall = 6,
        kNumBlocks = 7,
    };

    std::array<size_t, kNumBlocks> block_bytes{};
    size_t own_used = 0;
    size_t extra_bytes = 0;
    size_t total_bytes = 0;
    size_t q_bytes = 0, o_bytes = 0, w16_bytes = 0;
    size_t x_bytes = 0, x16_bytes = 0;
    unsigned in_own_mask = 0;
    bool fits = false;
};

inline Compact17Plan compact17_plan(const Compact17Geom& g, size_t own_cap) {
    Compact17Plan p{};
    if (g.C <= 0 || g.dim <= 0 || g.hc <= 0 || g.hd <= 0 || g.q_lora <= 0 || g.o_lora <= 0 ||
        g.ix_heads <= 0 || g.ix_hd <= 0 || g.win <= 0 || g.A <= 0 || g.AI <= 0 || g.HQ <= 0 ||
        g.OG <= 0 || g.FF <= 0 || g.w16_elems == 0 || g.max_context == 0 || g.topk_stride == 0 ||
        g.cand_stride == 0 || g.bm_stride == 0 || g.picks <= 0 || g.h16_pad < 0)
        return p;

    // Preserve 16-bit Light16Map row addressing (lo + i < 65536).
    size_t max_picks = 0;
    if (!compact17_mul((size_t) g.C, (size_t) g.picks, max_picks) || max_picks > kCompact17LightMapMax)
        return p;

    if (g.has_eg && (g.eg_ngram <= 1 || g.eg_heads <= 0 || g.eg_hd <= 0 || (g.eg_hd % 32) != 0))
        return p;

    const size_t Z = (size_t) g.C;
    const size_t D = (size_t) g.dim;
    const size_t H = (size_t) g.hc;
    const size_t HD = (size_t) g.hd;
    const size_t A = (size_t) g.A;
    const size_t AI = (size_t) g.AI;
    const size_t HQ = (size_t) g.HQ;
    const size_t OG = (size_t) g.OG;
    const size_t FF = (size_t) g.FF;
    const size_t ES = 256;
    size_t ss = 0;
    if (!compact17_add(g.max_context, 64, ss)) return p;

    size_t q_b = 0, o_b = 0, w16_b = 0, ext_b = 0, qr16_b = 0;
    size_t h_b = 0, acc_b = 0, x_b = 0, x16_b = 0, topk_b = 0, cand_b = 0;
    size_t ahq = 0, zhd = 0, z_win = 0, z_win_hd = 0, z_ql = 0, z_h = 0, z_h_d = 0, z_d = 0;
    if (!compact17_mul(A, HQ, ahq) || !compact17_bytes(ahq, sizeof(float), q_b)) return p;
    o_b = q_b;
    if (!compact17_bytes(g.w16_elems, sizeof(uint16_t), w16_b)) return p;
    if (!compact17_add((size_t) g.win, Z, z_win) || !compact17_mul(z_win, HD, z_win_hd) ||
        !compact17_bytes(z_win_hd, sizeof(uint16_t), ext_b))
        return p;
    if (!compact17_mul(Z, (size_t) g.q_lora, z_ql) || !compact17_bytes(z_ql, sizeof(uint16_t), qr16_b))
        return p;
    if (!compact17_mul(Z, H, z_h) || !compact17_mul(z_h, D, z_h_d) ||
        !compact17_bytes(z_h_d, sizeof(float), h_b))
        return p;
    if (!compact17_mul(Z, D, z_d) || !compact17_bytes(z_d, sizeof(float), acc_b) ||
        !compact17_bytes(z_d, sizeof(uint16_t), x16_b))
        return p;
    x_b = acc_b;

    size_t z_tk = 0, z_cd = 0;
    if (!compact17_mul(Z, g.topk_stride, z_tk) || !compact17_bytes(z_tk, sizeof(int), topk_b)) return p;
    if (!compact17_mul(Z, g.cand_stride, z_cd) || !compact17_bytes(z_cd, sizeof(int), cand_b)) return p;

    // Block A = [ q | ext ]
    size_t blk_a = 0;
    if (!compact17_add(q_b, ext_b, blk_a)) return p;
    // Block B = [ o | w16 | qr16 ]
    size_t blk_b = 0;
    if (!compact17_add(o_b, w16_b, blk_b) || !compact17_add(blk_b, qr16_b, blk_b)) return p;

    // Verify Block A phase views.
    if (g.has_first) {
        size_t emb_b = 0;
        if (!compact17_bytes(z_d, sizeof(uint16_t), emb_b) || emb_b > q_b) return p;
    }
    if (g.has_eg) {
        size_t cols = 0, ehd_per = 0, per = 0, cols_ehd = 0, h1 = 0, es_h1 = 0;
        const size_t ehd = (size_t) g.eg_hd;
        size_t eg_rows_n = 0, eg_rows_b = 0, eg_x_n = 0, eg_x_b = 0, eg_x16_b = 0, eg_kv_n = 0, eg_kv_b = 0;
        size_t eg_tot = 0;
        if (!compact17_mul((size_t) (g.eg_ngram - 1), (size_t) g.eg_heads, cols) ||
            !compact17_add(ehd, ehd / 32, ehd_per) ||
            !compact17_mul(cols, ehd_per, per) ||
            !compact17_mul(cols, ehd, cols_ehd) ||
            !compact17_add(H, 1, h1) ||
            !compact17_mul(ES, h1, es_h1))
            return p;
        if (!compact17_mul(Z, per, eg_rows_n) || !compact17_bytes(eg_rows_n, 1, eg_rows_b)) return p;
        if (!compact17_mul(ES, cols_ehd, eg_x_n) ||
            !compact17_bytes(eg_x_n, sizeof(float), eg_x_b) ||
            !compact17_bytes(eg_x_n, sizeof(uint16_t), eg_x16_b))
            return p;
        if (!compact17_mul(es_h1, D, eg_kv_n) ||
            !compact17_bytes(eg_kv_n, sizeof(float), eg_kv_b))
            return p;
        if (!compact17_add(eg_rows_b, eg_x_b, eg_tot) || !compact17_add(eg_tot, eg_x16_b, eg_tot) ||
            !compact17_add(eg_tot, eg_kv_b, eg_tot) || eg_tot > q_b)
            return p;
    }
    // OUT view inside q: o16 | oa | oa16
    {
        size_t o16_b = 0, a_og = 0, oa_n = 0, oa_b = 0, oa16_b = 0, out_tot = 0;
        if (!compact17_bytes(ahq, sizeof(uint16_t), o16_b)) return p;
        if (!compact17_mul(A, OG, a_og) || !compact17_mul(a_og, (size_t) g.o_lora, oa_n) ||
            !compact17_bytes(oa_n, sizeof(float), oa_b) ||
            !compact17_bytes(oa_n, sizeof(uint16_t), oa16_b))
            return p;
        if (!compact17_add(o16_b, oa_b, out_tot) || !compact17_add(out_tot, oa16_b, out_tot) ||
            out_tot > q_b)
            return p;
    }
    // SHARED view inside q: x | glog
    {
        size_t glog_n = 0, glog_b = 0, shared_a = 0;
        if (!compact17_mul(Z, 1024, glog_n) || !compact17_bytes(glog_n, sizeof(float), glog_b)) return p;
        if (!compact17_add(x_b, glog_b, shared_a) || shared_a > q_b) return p;
    }
    // ROUTED view inside Block A (q | ext): x | h16
    {
        size_t h16_rows = 0, h16_n = 0, h16_b = 0, routed_a = 0;
        if (!compact17_add(Z, (size_t) g.h16_pad, h16_rows) ||
            !compact17_mul(h16_rows, FF, h16_n) ||
            !compact17_bytes(h16_n, sizeof(uint16_t), h16_b))
            return p;
        if (!compact17_add(x_b, h16_b, routed_a) || routed_a > blk_a) return p;
    }
    // Non-dereferenced cand alias inside q when !need_cand (preserves valid pointer arithmetic).
    if (!g.need_cand && cand_b > q_b) return p;

    // Verify Block B phase views.
    // PROJ view inside o: x16 | qr | kvr | cgr | lat16 | ikr
    {
        size_t qr_b = 0, kvr_b = 0, cgr_b = 0, lat16_n = 0, lat16_b = 0, ikr_n = 0, ikr_b = 0;
        size_t z2 = 0, proj_tot = x16_b;
        if (!compact17_bytes(z_ql, sizeof(float), qr_b)) return p;
        if (!compact17_mul(Z, HD, zhd) || !compact17_bytes(zhd, sizeof(float), kvr_b)) return p;
        cgr_b = kvr_b;
        if (!compact17_add(Z, 2, z2) ||
            !compact17_mul(z2, HD, lat16_n) || !compact17_bytes(lat16_n, sizeof(uint16_t), lat16_b) ||
            !compact17_mul(z2, (size_t) g.ix_hd, ikr_n) || !compact17_bytes(ikr_n, sizeof(float), ikr_b))
            return p;
        if (!compact17_add(proj_tot, qr_b, proj_tot) || !compact17_add(proj_tot, kvr_b, proj_tot) ||
            !compact17_add(proj_tot, cgr_b, proj_tot) || !compact17_add(proj_tot, lat16_b, proj_tot) ||
            !compact17_add(proj_tot, ikr_b, proj_tot) || proj_tot > o_b)
            return p;
    }
    // SHARED view inside o: x16 | sh16
    {
        size_t z_ff = 0, sh16_b = 0, shared_b = 0;
        if (!compact17_mul(Z, FF, z_ff) || !compact17_bytes(z_ff, sizeof(uint16_t), sh16_b)) return p;
        if (!compact17_add(x16_b, sh16_b, shared_b) || shared_b > o_b) return p;
    }
    // ROUTED view inside Block B (o | w16 | qr16): x16 | y; and warm_flow() y write strictly before w16.
    {
        size_t routed_b = 0, warm_end = 0;
        if (!compact17_add(x16_b, acc_b, routed_b) || routed_b > blk_b) return p;
        if (!compact17_add(x16_b, kCompact17WarmYBytes, warm_end) || warm_end > o_b) return p;
    }

    // Verify Block C (acc) phase views.
    // INDEX view inside acc: iq | scores | bm | ckr | latent | iw
    {
        size_t ai_ix = 0, iq_n = 0, iq_b = 0, sc_n = 0, sc_b = 0, bm_n = 0, bm_b = 0;
        size_t ckr_b = 0, lat_n = 0, lat_b = 0, iw_n = 0, iw_b = 0, z2 = 0, idx_tot = 0;
        if (!compact17_mul(AI, (size_t) g.ix_heads, ai_ix) ||
            !compact17_mul(ai_ix, (size_t) g.ix_hd, iq_n) ||
            !compact17_bytes(iq_n, sizeof(float), iq_b))
            return p;
        if (!compact17_mul(AI, ss, sc_n) || !compact17_bytes(sc_n, sizeof(float), sc_b)) return p;
        if (!compact17_mul(AI, g.bm_stride, bm_n) || !compact17_bytes(bm_n, sizeof(float), bm_b)) return p;
        if (!compact17_bytes(zhd, sizeof(float), ckr_b)) return p;
        if (!compact17_add(Z, 2, z2) || !compact17_mul(z2, HD, lat_n) ||
            !compact17_bytes(lat_n, sizeof(float), lat_b))
            return p;
        if (!compact17_mul(Z, 64, iw_n) || !compact17_bytes(iw_n, sizeof(float), iw_b)) return p;
        if (!compact17_add(idx_tot, iq_b, idx_tot) || !compact17_add(idx_tot, sc_b, idx_tot) ||
            !compact17_add(idx_tot, bm_b, idx_tot) || !compact17_add(idx_tot, ckr_b, idx_tot) ||
            !compact17_add(idx_tot, lat_b, idx_tot) || !compact17_add(idx_tot, iw_b, idx_tot) ||
            idx_tot > acc_b)
            return p;
    }
    // SHARED gate/up view inside acc: sg | su (both dead before s2 writes acc).
    {
        size_t z_ff = 0, sg_b = 0, sgsu_b = 0;
        if (!compact17_mul(Z, FF, z_ff) || !compact17_bytes(z_ff, sizeof(float), sg_b)) return p;
        if (!compact17_add(sg_b, sg_b, sgsu_b) || sgsu_b > acc_b) return p;
    }

    // Block Small: always-separate small buffers.
    size_t blk_small = 0;
    {
        size_t b_bounds = 0, b_mix = 0, b_8 = 0, b_64 = 0, b_pick = 0;
        size_t z32 = 0, z8 = 0, z64 = 0;
        if (!compact17_bytes(2048, sizeof(int), b_bounds)) return p;
        if (!compact17_mul(Z, 32, z32) || !compact17_bytes(z32, sizeof(float), b_mix)) return p;
        if (!compact17_mul(Z, 8, z8) || !compact17_bytes(z8, sizeof(float), b_8)) return p;
        if (!compact17_mul(Z, 64, z64) || !compact17_bytes(z64, sizeof(float), b_64)) return p;
        if (!compact17_bytes(max_picks, sizeof(int), b_pick)) return p;
        // bounds + mix + 5*(Z*8) [a_pre, a_post, f_pre, f_post, pre] + 2*(Z*64) [a_comb, f_comb] +
        // 4*(Z*picks) [ridx, rw, row_tok, pos]
        size_t t = 0;
        if (!compact17_add(t, b_bounds, t) || !compact17_add(t, b_mix, t)) return p;
        for (int i = 0; i < 5; ++i) if (!compact17_add(t, b_8, t)) return p;
        for (int i = 0; i < 2; ++i) if (!compact17_add(t, b_64, t)) return p;
        for (int i = 0; i < 4; ++i) if (!compact17_add(t, b_pick, t)) return p;
        blk_small = t;
    }

    p.block_bytes[Compact17Plan::kBlockH] = h_b;
    p.block_bytes[Compact17Plan::kBlockA] = blk_a;
    p.block_bytes[Compact17Plan::kBlockB] = blk_b;
    p.block_bytes[Compact17Plan::kBlockC] = acc_b;
    p.block_bytes[Compact17Plan::kBlockTopk] = topk_b;
    p.block_bytes[Compact17Plan::kBlockCand] = g.need_cand ? cand_b : 0;
    p.block_bytes[Compact17Plan::kBlockSmall] = blk_small;
    p.q_bytes = q_b;
    p.o_bytes = o_b;
    p.w16_bytes = w16_b;
    p.x_bytes = x_b;
    p.x16_bytes = x16_b;

    size_t total = 0;
    for (size_t b : p.block_bytes)
        if (!compact17_add(total, b, total)) return p;
    p.total_bytes = total;

    // Exact 7-block subset sum to maximize bytes placed inside own_cap.
    size_t best_own = 0;
    unsigned best_mask = 0;
    constexpr unsigned kAllMasks = 1u << Compact17Plan::kNumBlocks;
    for (unsigned mask = 0; mask < kAllMasks; ++mask) {
        size_t sum = 0;
        bool ok = true;
        for (int i = 0; i < Compact17Plan::kNumBlocks; ++i) {
            if (!(mask & (1u << i))) continue;
            if (p.block_bytes[i] == 0) { ok = false; break; }
            if (!compact17_add(sum, p.block_bytes[i], sum) || sum > own_cap) { ok = false; break; }
        }
        if (ok && sum > best_own) {
            best_own = sum;
            best_mask = mask;
        }
    }
    p.own_used = best_own;
    p.extra_bytes = total - best_own;
    p.in_own_mask = best_mask;
    p.fits = true;
    return p;
}

using Compact17Blocks = std::array<uint8_t*, Compact17Plan::kNumBlocks>;

inline bool compact17_place(Compact17Blocks& blk, const Compact17Plan& p, uint8_t* own, uint8_t* extra) {
    if (!p.fits || own == nullptr || (p.extra_bytes > 0 && extra == nullptr)) return false;
    size_t own_off = 0, ext_off = 0;
    for (int i = 0; i < Compact17Plan::kNumBlocks; ++i) {
        const size_t sz = p.block_bytes[i];
        if (sz == 0) continue;
        if (p.in_own_mask & (1u << i)) {
            if (sz > p.own_used - own_off) return false;
            blk[i] = own + own_off;
            own_off += sz;
        } else {
            if (sz > p.extra_bytes - ext_off) return false;
            blk[i] = extra + ext_off;
            ext_off += sz;
        }
    }
    return own_off == p.own_used && ext_off == p.extra_bytes;
}

template <class Chunk>
inline void compact17_apply(Chunk& c, const Compact17Geom& g, const Compact17Plan& p, const Compact17Blocks& blk) {
    struct Area {
        uint8_t* ptr = nullptr;
        size_t off = 0;
    };
    auto put = [](auto*& dst, size_t n, Area& a) {
        using T = std::remove_reference_t<decltype(*dst)>;
        dst = reinterpret_cast<T*>(a.ptr + a.off);
        a.off += (n * sizeof(T) + 255) & ~size_t(255);
    };

    const size_t Z = (size_t) g.C;
    const size_t D = (size_t) g.dim;
    const size_t H = (size_t) g.hc;
    const size_t HD = (size_t) g.hd;
    const size_t A = (size_t) g.A;
    const size_t AI = (size_t) g.AI;
    const size_t HQ = (size_t) g.HQ;
    const size_t OG = (size_t) g.OG;
    const size_t FF = (size_t) g.FF;
    const size_t ES = 256;
    const size_t ss = g.max_context + 64;

    // Block H
    {
        Area a{blk[Compact17Plan::kBlockH], 0};
        put(c.h, Z * H * D, a);
    }

    // Block A: [ q | ext ] + aliased views
    {
        uint8_t* const base = blk[Compact17Plan::kBlockA];
        Area primary{base, 0};
        put(c.q, A * HQ, primary);
        put(c.ext, ((size_t) g.win + Z) * HD, primary);

        if (g.has_first) {
            Area emb{base, 0};
            put(c.emb, Z * D, emb);
        }
        if (g.has_eg) {
            const size_t cols = (size_t) (g.eg_ngram - 1) * (size_t) g.eg_heads;
            const size_t ehd = (size_t) g.eg_hd;
            Area eg{base, 0};
            put(c.eg_rows, Z * cols * (ehd + ehd / 32), eg);
            put(c.eg_x, ES * cols * ehd, eg);
            put(c.eg_x16, ES * cols * ehd, eg);
            put(c.eg_kv, ES * (H + 1) * D, eg);
        }
        Area out{base, 0};
        put(c.o16, A * HQ, out);
        put(c.oa, A * OG * (size_t) g.o_lora, out);
        put(c.oa16, A * OG * (size_t) g.o_lora, out);

        Area shared_a{base, 0};
        put(c.x, Z * D, shared_a);
        put(c.glog, Z * 1024, shared_a);

        Area routed_a{base, p.x_bytes};
        put(c.h16, (Z + (size_t) g.h16_pad) * FF, routed_a);
    }

    // Block B: [ o | w16 | qr16 ] + aliased views
    {
        uint8_t* const base = blk[Compact17Plan::kBlockB];
        Area primary{base, 0};
        put(c.o, A * HQ, primary);
        put(c.w16, g.w16_elems, primary);
        put(c.qr16, Z * (size_t) g.q_lora, primary);

        Area proj{base, 0};
        put(c.x16, Z * D, proj);
        put(c.qr, Z * (size_t) g.q_lora, proj);
        put(c.kvr, Z * HD, proj);
        put(c.cgr, Z * HD, proj);
        put(c.lat16, (Z + 2) * HD, proj);
        put(c.ikr, (Z + 2) * (size_t) g.ix_hd, proj);

        Area shared_b{base, p.x16_bytes};
        put(c.sh16, Z * FF, shared_b);

        Area routed_b{base, p.x16_bytes};
        put(c.y, Z * D, routed_b);
    }

    // Block C: [ acc ] + index + shared gate/up views
    {
        uint8_t* const base = blk[Compact17Plan::kBlockC];
        Area primary{base, 0};
        put(c.acc, Z * D, primary);

        Area idx{base, 0};
        put(c.iq, AI * (size_t) g.ix_heads * (size_t) g.ix_hd, idx);
        put(c.scores, AI * ss, idx);
        put(c.bm, AI * g.bm_stride, idx);
        put(c.ckr, Z * HD, idx);
        put(c.latent, (Z + 2) * HD, idx);
        put(c.iw, Z * 64, idx);

        Area sgsu{base, 0};
        put(c.sg, Z * FF, sgsu);
        put(c.su, Z * FF, sgsu);
    }

    // Block Topk
    {
        Area a{blk[Compact17Plan::kBlockTopk], 0};
        put(c.topk, Z * g.topk_stride, a);
    }

    // Block Cand (or non-dereferenced alias in q when unused on this device)
    {
        Area a{g.need_cand ? blk[Compact17Plan::kBlockCand] : blk[Compact17Plan::kBlockA], 0};
        put(c.cand, Z * g.cand_stride, a);
    }

    // Block Small
    {
        Area a{blk[Compact17Plan::kBlockSmall], 0};
        put(c.bounds, 2048, a);
        put(c.mix, Z * 32, a);
        put(c.a_pre, Z * 8, a);
        put(c.a_post, Z * 8, a);
        put(c.a_comb, Z * 64, a);
        put(c.f_pre, Z * 8, a);
        put(c.f_post, Z * 8, a);
        put(c.f_comb, Z * 64, a);
        put(c.pre, Z * 8, a);
        put(c.ridx, Z * (size_t) g.picks, a);
        put(c.rw, Z * (size_t) g.picks, a);
        put(c.row_tok, Z * (size_t) g.picks, a);
        put(c.pos, Z * (size_t) g.picks, a);
    }
}

inline size_t compact17_keep_bytes(size_t base_floor, bool lazy_vision_here, size_t vision_bytes,
                                   size_t vision_lazy_margin, bool vision_chunk_lend_ok) {
    if (!lazy_vision_here) return base_floor;
    if (vision_chunk_lend_ok) return base_floor + kCompact17VisionHandleMargin;
    size_t need = base_floor;
    if (vision_lazy_margin <= SIZE_MAX - vision_bytes)
        need = std::max(need, vision_bytes + vision_lazy_margin);
    return need;
}

}  // namespace strata::ds4
