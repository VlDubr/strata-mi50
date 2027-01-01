#!/usr/bin/env python3
"""Exercise the actual MI50 workspace allocator and late four-card commit on the host."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get("CXX", "c++")
MODEL = (Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50/ds4_model.cu").read_text(encoding="utf-8")


def section(first, after):
    a = MODEL.index(first)
    return MODEL[a:MODEL.index(after, a)]


def harness():
    return (TEST.replace("@FIELDS@", section("struct Chunk {", "    int* bounds_pin"))
            .replace("@LAYOUT@", section("    struct Compact16 {", "    // the default chunk where"))
            .replace("@COMMIT@", section("    bool compact_chunks16()", "    int requested_long_chunk16("))
            .replace("@ENABLE@", section("long_chunk16 = requested_long_chunk16(dc);", "// the split: each layer"))
            .replace("@HAND@", section("    size_t x_cap() const", "    // the staging ring's size")))


TEST = r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
using std::size_t;
constexpr size_t MiB = 1u << 20;
constexpr int kPicks = 8, kH16Pad = 0, kWin = 16;
enum { cudaSuccess = 0 };
size_t align256(size_t n) { return (n + 255) & ~size_t(255); }
@FIELDS@
    bool flow = true;
    uint8_t *hand[2]{}, *eg_host[2]{};
    uint16_t *emb_host[2]{};
};
struct Model {
    struct Dev {
        int id = 0;
        size_t scratch = 0, free = 594 * MiB;
        std::vector<void*> allocs;
    };
    struct Src { bool remote = true; uint8_t* x_stage[4]{}; };
    struct Group { std::vector<int> mem{0}; };
    struct Layer { int prompt_slots = 40; };
    struct VisionTower {
        static constexpr int64_t kLazyMargin = 192;
        bool on = true;
        size_t bytes = 319 * MiB;
        int device() const { return 0; }
        bool lazy() const { return on; }
        size_t device_bytes() const { return bytes; }
    } vt;
    struct {
        int dim = 5120, hc = 4, hd = 512, q_lora = 1280, o_lora = 1024, ix_heads = 32, ix_hd = 128, win = 128;
    } g;
    struct { int eg_ngram = 4, eg_heads = 8, eg_hd = 256, eg_layers = 2; } pk;
    struct { int max_context = 262144; } o;
    int chunk = 768, long_chunk16 = 0;
    std::vector<Dev> devs{4};
    std::vector<Group> groups{4};
    std::vector<Layer> L{1};
    std::vector<Src> srcs{2};
    std::vector<std::unique_ptr<Chunk>> chunks;
    std::vector<void*> host_allocs;
    std::map<void*,size_t> pinned;
    std::array<size_t,4> old_bytes{};
    int device = 0, operation = 0, fail = -1, shrink = -1;
    int requested_long_chunk16(const char* dc) const { return dc ? 0 : 3072; }
    bool enable(const char* dc = nullptr) {
        @ENABLE@
        return defer_long16;
    }
    int workspace_chunk() const { return std::max(chunk,long_chunk16); }
    size_t ckv_rb() const { return 272; }
    size_t ik_rb() const { return 68; }
    size_t topk_stride() const { return 512; }
    size_t cand_stride() const { return 2048; }
    size_t bm_stride() const { return (o.max_context + 64) / 8 + 64; }
    @HAND@
    int cudaSetDevice(int id) { device = id; return 0; }
    int cudaMemGetInfo(size_t* fr, size_t* total) {
        auto& d = devs.at(device);
        *total = 32768 * MiB;
        *fr = d.free - d.scratch;
        if (d.scratch && device == shrink) *fr = 128 * MiB;
        return 0;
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
    template<class T> void pin(T*& dst, size_t n) {
        dst = static_cast<T*>(std::malloc(16));
        host_allocs.push_back(dst);
        assert(pinned.emplace(dst, n*sizeof(T)).second);
    }
    template<class T> bool halloc(T*& dst, size_t n, std::string&) {
        if (++operation == fail) return false;
        pin(dst,n);
        return true;
    }
    template<class T> bool hmap(T*& dst, size_t n, std::string& err) { return halloc(dst,n,err); }
    bool dalloc(Dev& d, uint8_t*& dst, size_t bytes, std::string&) {
        if (++operation == fail) return false;
        assert(bytes == align256(bytes));
        dst = new uint8_t[bytes];
        d.allocs.push_back(dst);
        d.scratch += bytes;
        return true;
    }
    @LAYOUT@
    @COMMIT@
    Model() {
        for (size_t i = 0; i < 4; ++i) {
            devs[i].id = int(i);
            chunks.emplace_back(std::make_unique<Chunk>());
            Chunk& c = *chunks[i];
            c.C = c.A = 768; c.AI = 32; c.HQ = 32768; c.OG = 8; c.FF = 2304;
            c.w16_elems = 8 * MiB;
            c.has_first = i == 0;
            c.has_eg = i == 0 || i == 1;
            const size_t have = old_bytes[i] = lay_chunk(c,768,nullptr);
            assert(have == 509894656u + c.has_first*7864320 + c.has_eg*(35651584+4866048));
            assert(lay_chunk(c,3072,nullptr) == 1005715456u + c.has_first*31457280 + c.has_eg*(35651584+19464192));
            assert(have == lay_chunk(c,768,nullptr,1) + lay_chunk(c,768,nullptr,2));
            // Reserve address space only. The test compares offsets without
            // touching the backing pages or requiring a GPU.
            c.own = new uint8_t[have];
            assert(lay_chunk(c,768,c.own) == have);
            for (int j = 0; j < 2; ++j) {
                pin(c.hand[j],chunk_hand_bytes());
                if (c.has_first) pin(c.emb_host[j],size_t(768)*5120);
                if (c.has_eg) pin(c.eg_host[j],size_t(768)*2*6336);
            }
        }
        srcs[1].remote = false;
        for (auto& slot : srcs[0].x_stage) pin(slot,x_cap()*(ckv_rb()+ik_rb()));
    }
    ~Model() {
        for (auto& c : chunks) delete[] c->own;
        for (auto& d : devs)
            for (void* p : d.allocs) delete[] static_cast<uint8_t*>(p);
        for (void* p : host_allocs) cudaFreeHost(p);
        assert(pinned.empty());
    }
    void fallback() {
        const auto hosts = host_allocs;
        const auto sizes = pinned;
        assert(!compact_chunks16());
        assert(!long_chunk16 && hosts == host_allocs && sizes == pinned);
        for (int i = 0; i < 4; ++i) {
            const auto& c = *chunks[i];
            assert(c.C == 768 && (void*)c.q == c.own && (void*)c.o == c.own + 96*MiB);
            assert(devs[i].allocs.empty() && devs[i].scratch == 0);
            for (auto* p : c.hand) assert(pinned.at(p) == chunk_hand_bytes());
            for (auto* p : c.emb_host) if (p) assert(pinned.at(p) == 768*5120*2);
            for (auto* p : c.eg_host) if (p) assert(pinned.at(p) == 768*2*6336);
        }
        for (auto* p : srcs[0].x_stage) assert(pinned.at(p) == x_cap()*(ckv_rb()+ik_rb()));
    }
    void verify(int i) {
        auto& c = *chunks[i];
        const auto& d = devs[i];
        assert(c.C == 3072 && d.allocs.size() == 1);
        assert(d.scratch == (i == 0 ? 60*MiB : 74055680));
        for (auto* p : c.hand) assert(pinned.at(p) == size_t(3072)*(81920+32+2048+8192));
        for (auto* p : c.emb_host) if (p) assert(pinned.at(p) == 3072*5120*2);
        for (auto* p : c.eg_host) if (p) assert(pinned.at(p) == 3072*2*6336);
        for (auto* p : srcs[0].x_stage) assert(pinned.at(p) == 3074*(ckv_rb()+ik_rb()));
        for (auto* p : srcs[1].x_stage) assert(!p);
        // Independent live intervals, including wide-index Q/O, snapshots,
        // the last partial attention slab and the two FFN projections.
        enum { EMB=1, EG=2, PROJ=4, IX=8, ATTN=16, OUT=32, SHARED=64, ROUTED=128, ALL=255 };
        struct Range { uintptr_t a,b; int phase; };
        std::vector<Range> seen;
        auto add = [&](auto* p, size_t n, int phase = ALL) {
            uintptr_t a = reinterpret_cast<uintptr_t>(p), b = a + n*sizeof(*p);
            const auto fits = [&](const void* block, size_t size) {
                auto start = reinterpret_cast<uintptr_t>(block);
                return a >= start && (a-start)%256 == 0 && b <= start+size;
            };
            assert(a < b && (fits(c.own,old_bytes[i]) || fits(d.allocs[0],d.scratch)));
            for (auto r : seen) if (phase&r.phase) assert(b<=r.a || a>=r.b);
            seen.push_back({a,b,phase});
        };
        constexpr size_t Z=3072, D=5120, FF=2304;
        add(c.h,Z*4*D); add(c.topk,Z*512); add(c.cand,Z*2048); add(c.pre,Z*8);
        add(c.mix,Z*32); add(c.a_pre,Z*8); add(c.a_post,Z*8); add(c.a_comb,Z*64);
        add(c.f_pre,Z*8); add(c.f_post,Z*8); add(c.f_comb,Z*64);
        add(c.bounds,2048); add(c.w16,8*MiB); add(c.pos,Z*8); add(c.row_tok,Z*8);
        add(c.rw,Z*8); add(c.ridx,Z*8); add(c.qr16,Z*1280); add(c.ext,(Z+128)*512);
        if (c.has_first) add(c.emb,Z*D,EMB);
        if (c.has_eg) {
            add(c.eg_x,256*24*256); add(c.eg_x16,256*24*256); add(c.eg_kv,256*5*D);
            add(c.eg_rows,Z*6336,EG);
        }
        add(c.x,Z*D,PROJ|SHARED|ROUTED); add(c.x16,Z*D,PROJ|SHARED|ROUTED);
        add(c.qr,Z*1280,PROJ); add(c.kvr,Z*512,PROJ); add(c.cgr,Z*512,PROJ);
        add(c.lat16,(Z+2)*512,PROJ); add(c.ikr,(Z+2)*128,PROJ);
        add(c.latent,(Z+2)*512,PROJ|IX); add(c.ckr,Z*512,PROJ|IX); add(c.iw,Z*64,PROJ|IX);
        add(c.iq,32*32*128,IX); add(c.scores,32*262208,IX); add(c.bm,32*32840,IX);
        add(c.q,768*32768,IX|ATTN); add(c.o,768*32768,IX|ATTN|OUT);
        add(c.o16,768*32768,OUT); add(c.oa,768*8192,OUT); add(c.oa16,768*8192,OUT);
        add(c.acc,Z*D,ATTN|OUT|SHARED|ROUTED); add(c.glog,Z*1024,SHARED|ROUTED);
        add(c.sg,Z*FF,SHARED); add(c.su,Z*FF,SHARED); add(c.sh16,Z*FF,SHARED);
        add(c.h16,Z*FF,ROUTED); add(c.y,Z*D,ROUTED);
    }
};

int main() {
    unsetenv("DS4_FAT_PIECE");
    int operations = 0;
    {
        Model m;
        unsetenv("DS4_MI50_COMPACT16");
        assert(!m.enable() && m.long_chunk16 == 3072);
        setenv("DS4_MI50_COMPACT16","2",1);
        assert(!m.enable() && m.long_chunk16 == 3072);
        setenv("DS4_MI50_COMPACT16","1",1);
        assert(!m.enable("768") && !m.long_chunk16);
        assert(m.enable() && !m.long_chunk16);
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
        const auto count = m.host_allocs.size();
        assert(m.compact_chunks16() && m.long_chunk16 == 3072 && m.chunk == 768);
        assert(m.host_allocs.size() == count);
        for (int i = 0; i < 4; ++i) m.verify(i);
        operations = m.operation;
        assert(operations == int(count)+4);
#else
        m.fallback();
#endif
    }
    for (int step = 1; step <= operations; ++step) {
        Model m;
        m.fail = step;
        m.fallback();
        assert(m.operation == step);
    }
    if (operations) {
        for (int i = 0; i < 4; ++i) {
            Model m;
            m.shrink = i;
            m.fallback();
            assert(m.operation == operations);
        }
        Model m;
        m.devs[0].free = (319+192+60)*MiB-1;
        m.fallback();
        m.vt.on = false;
        m.devs[3].free = 384*MiB+74055680-1;
        m.fallback();
        m.devs[3].free++;
        m.chunks[2]->borrow = true;
        m.fallback();
        m.chunks[2]->borrow = false;
        m.chunks[2]->A = 512;
        m.fallback();
        m.chunks[2]->A = 768;
        // A shorter *configured* context can grow AI from 32 to 96.
        // Its index data no longer fits in the 60 MiB accumulator.
        m.o.max_context = 131072;
        m.chunks[0]->AI = 96;
        m.fallback();
        m.o.max_context = 262144;
        m.chunks[0]->AI = 32;
        // Engram input wider than Q cannot share that slab.
        m.pk.eg_hd = 2048;
        m.fallback();
        m.pk.eg_hd = 256;
        m.chunks[2]->flow = false;
        m.fallback();
        m.chunks[2]->flow = true;
        m.groups[2].mem.push_back(3);
        m.fallback();
        m.groups[2].mem.pop_back();
        m.L.front().prompt_slots = 0;
        m.fallback();
        m.L.front().prompt_slots = 40;
        setenv("DS4_FAT_PIECE","2048",1);
        m.fallback();
        unsetenv("DS4_FAT_PIECE");
        assert(m.operation == 0);
        m.vt.on = true;
        m.devs[0].free++;
        assert(m.compact_chunks16());
        for (int i = 0; i < 4; ++i) m.verify(i);
    }
}
'''


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class TestCompact16(unittest.TestCase):
    def test_load_order(self):
        order = ["if (defer_long16) long_chunk16 = 0;", "if (!hmap(sr.x_stage[sl]",
                 "while (chunk > 0 && !alloc_chunks(aerr))", "if (!place_experts(err))",
                 "if (!load_experts(err))", "if (all_flow && !init_prompt_shadow(err))",
                 "if (defer_long16 && !compact_chunks16())", "workers.back()->start();", "start_warm();"]
        positions = [MODEL.index(v) for v in order]
        self.assertEqual(positions, sorted(positions))

    def test_workspace(self):
        flags = ["-O1", "-std=c++17", "-Wall", "-Wextra", "-Werror"]
        if os.environ.get("UBSAN") == "1":
            flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        with tempfile.TemporaryDirectory(prefix="strata-compact16-") as tmp:
            path = Path(tmp) / "probe"
            for options in [[], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]]:
                with self.subTest(options=options):
                    subprocess.run([CXX, *flags, *options, "-x", "c++", "-", "-o", str(path)],
                                   input=harness(), text=True, check=True)
                    result = subprocess.run([str(path)], cwd=tmp, timeout=30, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr.count("extra after expert placement"), 8 if options else 0)


if __name__ == "__main__":
    unittest.main()
