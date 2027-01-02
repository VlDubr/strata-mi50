#!/usr/bin/env python3
"""Host-only verification of DS4_MI50_COMPACT17 layout, lifetimes, headroom, rollback and vision lending.

CXX=g++ UBSAN=1 python3 tools/test_mi50_compact17.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_compact17.py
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
    return (TEST
            .replace("@FIELDS@", section("struct Chunk {", "    int* bounds_pin"))
            .replace("@LAYOUT@", section("    struct Compact16 {", "    // the default chunk where"))
            .replace("@REQUEST@", section("    int requested_long_chunk16(", "    bool alloc_chunks("))
            .replace("@COMMIT17@", section("    bool compact_chunks17(int rows)", "    static bool woa_slab17_rows("))
            .replace("@ENABLE@", section("long_chunk16 = requested_long_chunk16(dc);", "// the split: each layer"))
            .replace("@HAND@", section("    size_t x_cap() const", "    // the staging ring's size"))
            .replace("@VISION_LEND@", section("    bool vision_lend(size_t bytes,", "    // after the run (every device")))


TEST = r'''
#include "ds4_compact17.hpp"
#include "ds4_egemm17.hpp"
#include "ds4_index_slab.hpp"
#include "ds4_prompt_meta16.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

using std::size_t;
constexpr size_t MiB = 1u << 20;
constexpr int kPicks = 8, kWin = 16;
#if defined(STRATA_USE_HIP)
constexpr size_t kH16Pad = 16;
#else
constexpr size_t kH16Pad = 0;
#endif
enum { cudaSuccess = 0 };
size_t align256(size_t n) { return (n + 255) & ~size_t(255); }
#define CK(x) do { if ((x) != cudaSuccess) { err = "cuda error"; return false; } } while (0)

@FIELDS@
    bool flow = true;
    int cs_val = 0;
    void* cs = nullptr;
    uint8_t *hand[2]{}, *eg_host[2]{};
    uint16_t *emb_host[2]{};
};

struct Model {
    struct Dev {
        int id = 0;
        void* st = nullptr;
        size_t scratch = 0;
        size_t free = 0;
        uint8_t* tail = nullptr;
        size_t tail_bytes = 0, tail_step = 0;
        std::vector<void*> allocs;
    };
    struct Src { bool remote = true; uint8_t* x_stage[4]{}; };
    struct Group { std::vector<int> mem{0}; };
    struct Layer {
        int il = 0, dev = 0, nm = 1, prompt_slots = 40;
        int n_main = 0, n_slots = 0, pv_n = 0;
        uint8_t* xbase = nullptr;
        bool mtp = false, cand_src = false, uses_cand = false;
    };
    struct Worker {
        bool is_idle = true;
        bool idle() const { return is_idle; }
    };
    struct VisionTower {
        static constexpr int64_t kLazyMargin = 192;
        bool on = true;
        size_t bytes = 334167552u;   // exact measured 318.6875 MiB from p16e-counters.log
        int device() const { return 0; }
        bool lazy() const { return on; }
        size_t device_bytes() const { return bytes; }
    } vt;
    struct {
        bool glm5 = false;
        int dim = 5120, nl = 40, n_mtp = 0, ff = 2304, n_exp = 384;
        int hc = 4, hd = 512, q_lora = 1280, o_lora = 1024, ix_heads = 32, ix_hd = 128, win = 128;
        int cand_src = 20, cand_topk = 2048, cand_blk = 8;
    } g;
    struct { bool gguf = true; int eg_ngram = 4, eg_heads = 8, eg_hd = 256, eg_layers = 2; } pk;
    struct {
        bool expert_cache = false, verbose = false;
        int prefill_chunk = 768, mmap_experts = 0, max_context = 262144;
    } o;
    struct cudaDeviceProp { const char* gcnArchName; };

    int chunk = 768, long_chunk16 = 0;
    bool trim_chunk_cand = true;
    bool borrow_flag = false;
    bool lent = false, vision_chunk_ok = false, vision_chunk_lent = false, pipe_active = false;
    bool ln_one = false, ln_land = false;
    size_t vision_chunk_bytes = 0;
    std::atomic<bool> flow_used{false};
    std::mutex warm_mu;
    std::vector<Dev> devs{4};
    std::vector<Group> groups{4};
    std::vector<Layer> L;
    std::vector<Src> srcs{2};
    std::vector<std::unique_ptr<Chunk>> chunks;
    std::vector<std::unique_ptr<Worker>> workers, prompt_workers;
    std::vector<void*> host_allocs;
    std::map<void*, size_t> pinned;
    std::array<size_t, 4> old_bytes{};
    const char* arch[4] = {"gfx906", "gfx906:sramecc+", "gfx906", "gfx906:xnack-"};
    int device = 0, operation = 0, fail = -1, shrink = -1;
    int borrow_end_calls = 0, memset_calls = 0;
    size_t last_memset_bytes = 0;

    static const Layer& member(const Layer& l, int) { return l; }
    static size_t unit(const Layer&) { return 11u << 20; }
    bool one_gpu_or(const char* key) const { assert(!std::strcmp(key, "DS4_BORROW")); return borrow_flag; }
    void cache_drain() {}
    bool rc_in_tail() const { return false; }
    void rc_drain() {}
    void borrow_end() { ++borrow_end_calls; lent = false; }

    int cudaGetDeviceProperties(cudaDeviceProp* p, int id) const {
        p->gcnArchName = arch[id];
        return cudaSuccess;
    }
    int cudaSetDevice(int id) { device = id; return cudaSuccess; }
    int cudaStreamSynchronize(void*) { return cudaSuccess; }
    int cudaMemsetAsync(void* p, int v, size_t n, void*) {
        ++memset_calls;
        last_memset_bytes = n;
        // Touch only head/tail pages in the mock so sparse allocations stay fast.
        auto* b = static_cast<uint8_t*>(p);
        if (n > 0) {
            const size_t head = std::min<size_t>(n, 4096);
            std::memset(b, v, head);
            if (n > head) std::memset(b + n - 4096, v, 4096);
        }
        return cudaSuccess;
    }
    int cudaMemGetInfo(size_t* fr, size_t* total) {
        auto& d = devs.at(device);
        *total = 32768 * MiB;
        *fr = d.free >= d.scratch ? d.free - d.scratch : 0;
        if (d.scratch && device == shrink) *fr = 128 * MiB;
        return cudaSuccess;
    }
    void cudaGetLastError() {}
    void cudaFree(void* p) {
        assert(p == devs.at(device).allocs.back());
        delete[] static_cast<uint8_t*>(p);
    }
    void cudaFreeHost(void* p) {
        assert(pinned.erase(p) == 1);
        std::free(p);
    }
    template <class T> void pin(T*& dst, size_t n) {
        dst = static_cast<T*>(std::malloc(16));
        host_allocs.push_back(dst);
        assert(pinned.emplace(dst, n * sizeof(T)).second);
    }
    template <class T> bool halloc(T*& dst, size_t n, std::string&) {
        if (++operation == fail) return false;
        pin(dst, n);
        return true;
    }
    template <class T> bool hmap(T*& dst, size_t n, std::string& err) { return halloc(dst, n, err); }
    bool dalloc(Dev& d, uint8_t*& dst, size_t bytes, std::string&) {
        if (++operation == fail) return false;
        assert(bytes > 0 && bytes == align256(bytes));
        dst = new uint8_t[bytes];
        d.allocs.push_back(dst);
        d.scratch += bytes;
        return true;
    }

    int workspace_chunk() const { return std::max(chunk, long_chunk16); }
    size_t ckv_rb() const { return 272; }
    size_t ik_rb() const { return 68; }
    size_t topk_stride() const { return 512; }
    size_t cand_stride() const { return 2048; }
    size_t bm_stride() const { return (size_t) (o.max_context + 64) / 8 + 64; }
    bool enable(const char* dc = nullptr) {
        @ENABLE@
        return defer_long16;
    }
    @HAND@
    @LAYOUT@
    @REQUEST@
    @COMMIT17@
    @VISION_LEND@

    Model() {
        // Exact pre-extra free VRAM measured on perf16e (p16e-counters.log).
        const size_t free_pre[4] = {
            555745280u + 62914560u,   // GPU0: 590.000 MiB
            549453824u + 74055680u,   // GPU1: 594.625 MiB
            543162368u + 74055680u,   // GPU2: 588.625 MiB
            545259520u + 74055680u,   // GPU3: 590.625 MiB
        };
        L.resize(40);
        for (int il = 0; il < 40; ++il) {
            L[il].il = il;
            L[il].dev = il / 10;   // DS4_SPLIT=10,10,10,10
            L[il].cand_src = (il == g.cand_src);
            L[il].uses_cand = (il > g.cand_src);
        }
        for (size_t i = 0; i < 4; ++i) {
            devs[i].id = int(i);
            devs[i].free = free_pre[i];
            chunks.emplace_back(std::make_unique<Chunk>());
            Chunk& c = *chunks[i];
            c.C = c.A = 768; c.AI = 32; c.HQ = 32768; c.OG = 8; c.FF = 2304;
            c.w16_elems = 8 * MiB;
            c.has_first = (i == 0);
            c.has_eg = (i == 0 || i == 1);
            const size_t have = old_bytes[i] = lay_chunk(c, 768, nullptr);
            c.own = new uint8_t[have];
            c.own_bytes = have;
            assert(lay_chunk(c, 768, c.own) == have);
            for (int j = 0; j < 2; ++j) {
                pin(c.hand[j], chunk_hand_bytes());
                if (c.has_first) pin(c.emb_host[j], size_t(768) * 5120);
                if (c.has_eg) pin(c.eg_host[j], size_t(768) * 2 * 6336);
            }
            workers.push_back(std::make_unique<Worker>());
            prompt_workers.push_back(std::make_unique<Worker>());
        }
        srcs[1].remote = false;
        for (auto& slot : srcs[0].x_stage) pin(slot, x_cap() * (ckv_rb() + ik_rb()));
    }
    ~Model() {
        for (auto& c : chunks) delete[] c->own;
        for (auto& d : devs)
            for (void* p : d.allocs) delete[] static_cast<uint8_t*>(p);
        for (void* p : host_allocs) cudaFreeHost(p);
        assert(pinned.empty());
    }

    void fallback(int rows) {
        const auto hosts = host_allocs;
        const auto sizes = pinned;
        assert(!compact_chunks17(rows));
        assert(!long_chunk16 && hosts == host_allocs && sizes == pinned);
        for (int i = 0; i < 4; ++i) {
            const auto& c = *chunks[i];
            assert(c.C == 768 && (void*) c.q == c.own && (void*) c.o == c.own + 96 * MiB);
            assert(devs[i].allocs.empty() && devs[i].scratch == 0);
            for (auto* p : c.hand) assert(pinned.at(p) == chunk_hand_bytes());
            for (auto* p : c.emb_host) if (p) assert(pinned.at(p) == 768 * 5120 * 2);
            for (auto* p : c.eg_host) if (p) assert(pinned.at(p) == 768 * 2 * 6336);
        }
        for (auto* p : srcs[0].x_stage) assert(pinned.at(p) == x_cap() * (ckv_rb() + ik_rb()));
    }

    void verify(int i, int rows, bool expect_cand) {
        auto& c = *chunks[i];
        const auto& d = devs[i];
        const size_t Z = (size_t) rows, D = 5120, FF = 2304;
        assert(c.C == rows);
        assert(d.allocs.size() == (d.scratch > 0 ? 1u : 0u));
        for (auto* p : c.hand) assert(pinned.at(p) == Z * (81920 + 32 + 2048 + 8192));
        for (auto* p : c.emb_host) if (p) assert(pinned.at(p) == Z * 5120 * 2);
        for (auto* p : c.eg_host) if (p) assert(pinned.at(p) == Z * 2 * 6336);
        for (auto* p : srcs[0].x_stage) assert(pinned.at(p) == (Z + 2) * (ckv_rb() + ik_rb()));
        for (auto* p : srcs[1].x_stage) assert(!p);

        // Complete stream-ordered phase lifetime chart (including EGEMM17, wide index_slab,
        // shared s1/s3 -> s2, routed FFN with kH16Pad, and warm_flow()).
        enum Phase : unsigned {
            EMB     = 1u << 0,
            EG      = 1u << 1,
            PROJ    = 1u << 2,
            IX      = 1u << 3,
            ATTN    = 1u << 4,
            OUT     = 1u << 5,
            SHARED  = 1u << 6,
            S2_DIAG = 1u << 7,
            ROUTED  = 1u << 8,
            WARM    = 1u << 9,
            PERM    = (1u << 10) - 1u,
        };
        struct Range { uintptr_t a, b; unsigned phase; const char* name; };
        std::vector<Range> seen;
        auto fits_block = [&](uintptr_t a, uintptr_t b, const void* block, size_t size) {
            if (!block || !size) return false;
            const auto start = reinterpret_cast<uintptr_t>(block);
            return a >= start && (a - start) % 256 == 0 && b <= start + size;
        };
        auto add = [&](auto* p, size_t n, unsigned phase, const char* name) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            const uintptr_t b = a + n * sizeof(*p);
            const bool in_own = fits_block(a, b, c.own, old_bytes[i]);
            const bool in_ext = !d.allocs.empty() && fits_block(a, b, d.allocs[0], d.scratch);
            assert(a < b && (in_own || in_ext));
            for (const auto& r : seen) {
                if (phase & r.phase) {
                    if (!(b <= r.a || a >= r.b)) {
                        std::fprintf(stderr, "OVERLAP GPU%d rows=%d: %s vs %s (phase 0x%x)\n",
                                     i, rows, name, r.name, phase & r.phase);
                        assert(false);
                    }
                }
            }
            seen.push_back({a, b, phase, name});
        };

        // Permanent across layers & handoffs
        add(c.h, Z * 4 * D, PERM & ~WARM, "h");
        add(c.h, size_t(16) * 4 * D, WARM, "h_warm");
        add(c.pre, Z * 8, PERM, "pre");
        add(c.topk, Z * 512, PERM, "topk");
        add(c.bounds, 2048, PERM, "bounds");
        if (expect_cand) {
            add(c.cand, Z * 2048, PERM, "cand");
        } else {
            // Valid non-dereferenced pointer range inside c.q (no UB on pointer arithmetic).
            const uintptr_t a = reinterpret_cast<uintptr_t>(c.cand);
            const uintptr_t b = a + Z * 2048 * sizeof(int);
            const uintptr_t q0 = reinterpret_cast<uintptr_t>(c.q);
            assert(a == q0 && b <= q0 + size_t(768) * 32768 * sizeof(float));
        }

        // Small per-layer control buffers (always independent)
        add(c.mix, Z * 32, PROJ | SHARED | WARM, "mix");
        add(c.a_pre, Z * 8, PROJ | IX | ATTN | OUT | SHARED, "a_pre");
        add(c.a_post, Z * 8, PROJ | IX | ATTN | OUT, "a_post");
        add(c.a_comb, Z * 64, PROJ | IX | ATTN | OUT, "a_comb");
        add(c.f_pre, Z * 8, SHARED | S2_DIAG | ROUTED, "f_pre");
        add(c.f_post, Z * 8, SHARED | S2_DIAG | ROUTED, "f_post");
        add(c.f_comb, Z * 64, SHARED | S2_DIAG | ROUTED, "f_comb");
        add(c.ridx, Z * kPicks, SHARED | S2_DIAG, "ridx");
        add(c.rw, Z * kPicks, SHARED | S2_DIAG | ROUTED, "rw");
        add(c.row_tok, Z * kPicks, SHARED | S2_DIAG | ROUTED, "row_tok");
        add(c.pos, Z * kPicks, SHARED | S2_DIAG | ROUTED, "pos");

        // Weight reconstruction buffer: live in every gemm() phase and WARM, dead in ROUTED.
        add(c.w16, 8 * MiB, EG | PROJ | IX | ATTN | OUT | SHARED | S2_DIAG, "w16");
        add(c.w16, size_t(256) * D, WARM, "w16_warm");

        // Attention persistent buffers: dead before FFN starts.
        add(c.qr16, Z * 1280, PROJ | IX | ATTN | OUT, "qr16");
        add(c.ext, (Z + 128) * 512, PROJ | IX | ATTN | OUT, "ext");

        // EMB & EG
        if (c.has_first) add(c.emb, Z * D, EMB, "emb");
        if (c.has_eg) {
            add(c.eg_rows, Z * 6336, EG, "eg_rows");
            add(c.eg_x, 256 * 24 * 256, EG, "eg_x");
            add(c.eg_x16, 256 * 24 * 256, EG, "eg_x16");
            add(c.eg_kv, 256 * 5 * D, EG, "eg_kv");
        }

        // Activations
        add(c.x, Z * D, PROJ | SHARED | S2_DIAG | ROUTED, "x");
        add(c.x16, Z * D, PROJ | SHARED | S2_DIAG | ROUTED, "x16");
        add(c.x16, size_t(16) * D, WARM, "x16_warm");

        // PROJ & IX
        add(c.qr, Z * 1280, PROJ, "qr");
        add(c.kvr, Z * 512, PROJ, "kvr");
        add(c.cgr, Z * 512, PROJ, "cgr");
        add(c.lat16, (Z + 2) * 512, PROJ, "lat16");
        add(c.ikr, (Z + 2) * 128, PROJ, "ikr");
        add(c.latent, (Z + 2) * 512, PROJ | IX, "latent");
        add(c.ckr, Z * 512, PROJ | IX, "ckr");
        add(c.iw, Z * 64, PROJ | IX, "iw");
        add(c.iq, 32 * 32 * 128, IX, "iq");
        add(c.scores, 32 * 262208, IX, "scores");
        add(c.bm, 32 * 32840, IX, "bm");

        // Q/O slabs (EGEMM17 uses full c.o in EG; wide index_slab uses c.q & c.o in IX)
        add(c.q, size_t(768) * 32768, IX | ATTN, "q");
        add(c.o, size_t(768) * 32768, EG | IX | ATTN | OUT, "o");
        add(c.o16, size_t(768) * 32768, OUT, "o16");
        add(c.oa, size_t(768) * 8192, OUT, "oa");
        add(c.oa16, size_t(768) * 8192, OUT, "oa16");

        // Accumulator & Shared FFN (sg/su in acc before s2; sh16 outside acc)
        add(c.acc, Z * D, ATTN | OUT | S2_DIAG | ROUTED, "acc");
        add(c.glog, Z * 1024, SHARED | S2_DIAG, "glog");
        add(c.sg, Z * FF, SHARED, "sg");
        add(c.su, Z * FF, SHARED, "su");
        add(c.sh16, Z * FF, SHARED | S2_DIAG, "sh16");

        // Routed FFN & warm_flow() y write
        add(c.h16, (Z + kH16Pad) * FF, ROUTED, "h16");
        add(c.y, Z * D, ROUTED, "y");
        add(c.y, size_t(16) * 256, WARM, "y_warm");

        // Verify live EGEMM17 compatibility on Engram devices.
        if (c.has_eg) {
            setenv("DS4_MI50_EGEMM17", "1", 1);
            for (int T : {1, 256, 768, rows}) {
                strata::ds4::Engram17View ev;
                assert(strata::ds4::egemm17_plan(c, 4, 5120, 24, 256, 5 * 5120, 24 * 256, T, ev));
                assert(ev.x16 == reinterpret_cast<uint16_t*>(c.o));
            }
            unsetenv("DS4_MI50_EGEMM17");
        }

        // Verify live wide index_slab compatibility at T = rows.
        {
            const auto slab = strata::ds4::index_slab(c, true, rows, o.max_context, 32768, 1, 32, 128,
                                                      false, true, 2048, 8, bm_stride());
            assert(slab.rows > 32 && slab.score == c.q && slab.query == c.o && slab.blocks == c.scores);
        }

        // Verify 16-bit Light16Map addressing ceiling at T = rows (max picks = rows * 8 <= 65536).
        {
            assert(Z * kPicks <= 65536);
            std::vector<int> pkt(8192, 0), dev_pkt(8192, 0), b(2, 0);
            b[0] = (int) (Z * kPicks) - 16;
            b[1] = (int) (Z * kPicks);
            pkt[0] = b[1];
            pkt[1] = b[1];
            strata::ds4::prompt::LayerMeta meta;
            meta.words = 2;
            strata::ds4::prompt::Light16Map lm;
            lm.append(meta, pkt.data(), dev_pkt.data(), pkt.size(), b, 1, 1);
            assert(lm.rows != nullptr);
        }
    }
};

static void test_vision_lending() {
    Model m;
    const size_t need = m.vt.device_bytes() + strata::ds4::kCompact17VisionArenaPad;
    assert(m.chunks[0]->own_bytes > need);

    // Non-borrow mode: lends chunks[0]->own and zeroes on give_back.
    uint8_t* base = nullptr;
    std::string err;
    assert(!m.vision_lend(need, base, err)); // baseline and failed repacking keep the original policy
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    assert(m.compact_chunks17(4096) && m.vision_chunk_ok);
    assert(m.vision_lend(need, base, err));
    assert(base == m.chunks[0]->own && m.vision_chunk_lent && !m.lent && m.flow_used.load());
    std::memset(base, 0x5a, 4096);
    std::memset(base + align256(need) - 4096, 0x5a, 4096);

    // Double lend rejected.
    uint8_t* base2 = nullptr;
    assert(!m.vision_lend(need, base2, err));

    // Give back zeroes lent bytes and clears state without touching borrow_end().
    m.vision_give_back();
    assert(!m.vision_chunk_lent && m.borrow_end_calls == 0 && m.memset_calls == 1);
    assert(m.last_memset_bytes == align256(need));
    assert(base[0] == 0 && base[align256(need) - 1] == 0);

    // Rejected when pipe_active or any worker/prompt_worker is busy.
    m.pipe_active = true;
    assert(!m.vision_lend(need, base, err));
    m.pipe_active = false;
    m.workers[0]->is_idle = false;
    assert(!m.vision_lend(need, base, err));
    m.workers[0]->is_idle = true;
    m.prompt_workers[2]->is_idle = false;
    assert(!m.vision_lend(need, base, err));
    m.prompt_workers[2]->is_idle = true;

    // Rejected when request exceeds own_bytes.
    assert(!m.vision_lend(m.chunks[0]->own_bytes + 256, base, err));

    // Can lend again once idle.
    assert(m.vision_lend(need, base, err) && m.vision_chunk_lent);
    m.vision_give_back();
    assert(!m.vision_chunk_lent);
#else
    assert(!m.compact_chunks17(4096) && !m.vision_chunk_ok);
#endif

    // Borrow mode: falls back to d.tail and borrow_end().
    std::vector<uint8_t> tail(400 * MiB, 0);
    m.devs[0].tail = tail.data();
    m.devs[0].tail_bytes = tail.size();
    m.devs[0].tail_step = 11 * MiB;
    m.chunks[0]->borrow = true;
    assert(m.vision_lend(need, base, err));
    assert(m.lent && !m.vision_chunk_lent && base >= tail.data() && base < tail.data() + tail.size());
    m.vision_give_back();
    assert(!m.lent && m.borrow_end_calls == 1);
}

int main() {
    unsetenv("DS4_FAT_PIECE");
    unsetenv("DS4_FLOW");
    setenv("DS4_PROMPT_REUSE", "40", 1);

    // Env gating & opt-in checks.
    {
        Model m;
        unsetenv("DS4_MI50_COMPACT16");
        unsetenv("DS4_MI50_COMPACT17");
        setenv("DS4_MI50_LONG_CHUNK16", "4096", 1);
        assert(m.requested_long_chunk16(nullptr) == 0);
        assert(!m.enable() && m.long_chunk16 == 0);

        setenv("DS4_MI50_COMPACT17", "2", 1);
        assert(m.requested_long_chunk16(nullptr) == 0);

        setenv("DS4_MI50_COMPACT17", "1", 1);
        for (const char* bad : {"", "0", "768", "2048", "4097", "8192", "4096x"}) {
            setenv("DS4_MI50_LONG_CHUNK16", bad, 1);
            assert(m.requested_long_chunk16(nullptr) == 0);
            assert(!m.enable() && m.long_chunk16 == 0);
        }
        for (int rows : {3072, 3584, 3840, 4096}) {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "%d", rows);
            setenv("DS4_MI50_LONG_CHUNK16", buf, 1);
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
            assert(m.requested_long_chunk16(nullptr) == rows);
            assert(m.requested_long_chunk16("768") == 0);
            assert(m.enable() && m.long_chunk16 == 0);
#else
            assert(m.requested_long_chunk16(nullptr) == 0);
            assert(!m.enable() && m.long_chunk16 == 0);
#endif
        }
    }

    test_vision_lending();

    // Test all four supported row sizes with both trim_chunk_cand=true and false.
    int ops_4096 = 0;
    for (int rows : {3072, 3584, 3840, 4096}) {
        for (bool trim_cand : {true, false}) {
            Model m;
            m.trim_chunk_cand = trim_cand;
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
            const auto count = m.host_allocs.size();
            assert(m.compact_chunks17(rows) && m.long_chunk16 == rows && m.chunk == 768);
            assert(m.host_allocs.size() == count);
            for (int i = 0; i < 4; ++i) m.verify(i, rows, !trim_cand || i >= 2);
            if (rows == 3072 && trim_cand) {
                // GPU0 fits 3072 with zero extra allocation when cand is omitted!
                assert(m.devs[0].scratch == 0 && m.devs[0].allocs.empty());
            }
            if (rows == 4096 && trim_cand) {
                // Exact measured footprints against perf16e pre-extra free VRAM.
                assert(m.devs[0].scratch == 108797952u);   // 103.758 MiB
                assert(m.devs[1].scratch == 117186560u);   // 111.758 MiB
                assert(m.devs[2].scratch == 188874752u);   // 180.125 MiB
                assert(m.devs[3].scratch == 188874752u);   // 180.125 MiB
                ops_4096 = m.operation;
                assert(ops_4096 == int(count) + 4);
            }
            if (rows == 4096 && !trim_cand) {
                assert(m.devs[0].scratch == 140124160u);   // 133.633 MiB
                assert(m.devs[1].scratch == 150740992u);   // 143.758 MiB
                assert(m.devs[2].scratch == 188874752u);   // 180.125 MiB
                assert(m.devs[3].scratch == 188874752u);   // 180.125 MiB
            }
#else
            m.fallback(rows);
#endif
        }
    }

    // Exhaustive allocation failure rollback for every staged step at 4096.
    for (int step = 1; step <= ops_4096; ++step) {
        Model m;
        m.fail = step;
        m.fallback(4096);
        assert(m.operation == step);
    }

    if (ops_4096) {
        // Post-allocation free-memory shrink rollback on each GPU.
        for (int i = 0; i < 4; ++i) {
            Model m;
            m.shrink = i;
            m.fallback(4096);
            assert(m.operation == ops_4096);
        }

        // Exact 1-byte floor boundaries on GPU0 (416 MiB with vision chunk-lend) and GPU3 (384 MiB).
        {
            Model m;
            m.devs[0].free = (384 + 32) * MiB + 108797952u - 1;
            m.fallback(4096);
            m.devs[0].free += 1;
            assert(m.compact_chunks17(4096));
            for (int i = 0; i < 4; ++i) m.verify(i, 4096, i >= 2);
        }
        {
            Model m;
            m.devs[3].free = 384 * MiB + 188874752u - 1;
            m.fallback(4096);
            m.devs[3].free += 1;
            assert(m.compact_chunks17(4096));
            for (int i = 0; i < 4; ++i) m.verify(i, 4096, i >= 2);
        }
        // If vision tower is larger than chunks[0]->own, fallback to standalone vision floor (vt + 192 MiB).
        {
            Model m;
            m.vt.bytes = m.old_bytes[0] + 4096;
            m.devs[0].free = m.vt.bytes + 192 * MiB + 108797952u - 1;
            m.fallback(4096);
            m.devs[0].free += 1;
            assert(m.compact_chunks17(4096));
        }

        // Negative guards: all must fail cleanly before any allocation (operation == 0).
        Model m;
        m.fallback(2048);
        m.fallback(8192);
        m.chunks[2]->borrow = true;  m.fallback(4096); m.chunks[2]->borrow = false;
        m.chunks[2]->A = 512;        m.fallback(4096); m.chunks[2]->A = 768;
        m.chunks[0]->AI = 128;       m.fallback(4096); m.chunks[0]->AI = 32;  // scores+bm > 80 MiB acc
        m.pk.eg_hd = 2048;           m.fallback(4096); m.pk.eg_hd = 256;      // eg > 96 MiB q
        m.chunks[2]->flow = false;   m.fallback(4096); m.chunks[2]->flow = true;
        m.groups[2].mem.push_back(3); m.fallback(4096); m.groups[2].mem.pop_back();
        m.L.front().prompt_slots = 0; m.fallback(4096); m.L.front().prompt_slots = 40;
        setenv("DS4_FAT_PIECE", "2048", 1); m.fallback(4096); unsetenv("DS4_FAT_PIECE");
        assert(m.operation == 0);
        assert(m.compact_chunks17(4096));
        for (int i = 0; i < 4; ++i) m.verify(i, 4096, i >= 2);
    }
    return 0;
}
'''


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class TestCompact17(unittest.TestCase):
    def test_load_order(self):
        order = [
            "if (defer_long16) long_chunk16 = 0;",
            "if (!hmap(sr.x_stage[sl]",
            "while (chunk > 0 && !alloc_chunks(aerr))",
            "if (!place_experts(err))",
            "if (!load_experts(err))",
            "if (all_flow && !init_prompt_shadow(err))",
            "compact_chunks17(requested_long_chunk16(dc))",
            "if (defer_long16 && !compact_chunks16())",
            "workers.back()->start();",
            "start_warm();",
        ]
        positions = [MODEL.index(v) for v in order]
        self.assertEqual(positions, sorted(positions))

    def test_compact17_workspace_and_lifetimes(self):
        flags = ["-O1", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(SRC)]
        if os.environ.get("UBSAN") == "1":
            flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        with tempfile.TemporaryDirectory(prefix="strata-compact17-") as tmp:
            path = Path(tmp) / "probe"
            for options in [[], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]]:
                with self.subTest(options=options):
                    subprocess.run(
                        [CXX, *flags, *options, "-x", "c++", "-", "-o", str(path)],
                        input=harness(), text=True, check=True,
                    )
                    result = subprocess.run([str(path)], cwd=tmp, timeout=60, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    if options:
                        self.assertIn("compact17 (4096 rows):", result.stderr)
                        self.assertIn("vision chunk-lend", result.stderr)
                        self.assertIn("cand omitted", result.stderr)
                    else:
                        self.assertNotIn("compact17 (4096 rows):", result.stderr)


if __name__ == "__main__":
    unittest.main()
