#!/usr/bin/env python3
"""Compare prompt flow metadata across ring wraps, mixed batches and changes of virtual slots."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get("CXX", "c++")
SOURCE = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def harness():
    src = (SOURCE / "ds4_model.cu").read_text(encoding="utf-8")

    def snippet(first, after):
        begin = src.index(first)
        return src[begin:src.index(after, begin)]

    return (TEST.replace("@PACK@", snippet("prompt::LayerMeta meta;", "while (c.n_comp < le)"))
            .replace("@BATCH@", snippet("const int n = (int) (i1 - i0);\n            const size_t offset",
                                        "if (c.free_head.empty())"))
            .replace("@MAP@", snippet("if (!c.meta16 || wp.k == 0", "moe_sort(")))


TEST = r'''
#include "ds4_prompt_meta16.hpp"
#include <cassert>
#include <cstring>
#include <random>
#include <string>
using namespace strata::ds4;
using std::size_t;
#define CK(expr) do { expr; } while (0)
enum { cudaMemcpyHostToDevice = 1 };
static size_t copies;
static void cudaMemcpyAsync(int* out, const int* in, size_t n, int, int) {
    std::memcpy(out, in, n);
    ++copies;
}
static void cudaStreamWaitEvent(int, int, int) {}
struct Chunk {
    struct Item {
        int v;
        const uint8_t* reuse_from;
        uint8_t* reuse_to;
        bool resident_batch;
    };
    std::vector<Item> items;
    std::vector<int> ring_fill;
    int *bc_pin, *bc_dev;
    uint8_t* ring;
    size_t base, n_batch = 0, ring_stride = 16;
    int bc_n = 386, bc_w;
    bool prompt_direct = true, reuse_enabled = true, trace_fences = true, meta16 = false, light16 = false;
    prompt::Light16Map light_map;
    int meta_copies = 0, meta_batches = 0, meta_slots = 0, meta_layers = 0;
    struct { int fill_waits = 0, active_batches = 0; } fences;
};
static auto& fit(Chunk& c, size_t i) { return c.items.at(i - c.base); }
static std::minstd_rand rng(24497);
static size_t old_dma, new_dma, mixed_batches;
static bool compare(int width, int nv, int mode, int resident) {
    Chunk c;
    c.bc_w = ((width + 2) & ~1) + 2 * width;
    c.ring_fill.resize(width);
    std::vector<int> cpu(c.bc_n*c.bc_w), gpu(cpu.size());
    std::vector<uint8_t> slots((width+2)*c.ring_stride), residents(384*c.ring_stride);
    c.bc_pin = cpu.data();
    c.bc_dev = gpu.data();
    c.ring = slots.data();
    const size_t R = width, lb = c.base = rng() % 10000000;
    std::vector<int> b{301};
    for (int v = 0; v < nv; ++v) {
        const int rows = rng()%4 == 0 ? 0 : (int)(1 + rng()%64);
        b.push_back(b.back() + rows);
        if (v < resident || (!rows && (rng() & 1))) continue;
        const unsigned p = mode == 0 ? 0 : mode == 1 ? 1 : rng()%3;
        auto* address = residents.data() + v*c.ring_stride;
        c.items.push_back({v, p == 1 ? address : nullptr, p == 2 ? address : nullptr, bool(p == 1)});
    }
    const size_t n_lay = c.items.size(), le = lb + n_lay;
    // Items for the next layer are already queued. Never include these.
    c.items.push_back({-1, nullptr, nullptr, false});
    const int d = 0, T = 768, s = 0;
    struct { int prompt_slots, pv_n; } L0{40, resident};
    std::string err;
    std::vector<uintptr_t> trace[3];
    for (int pass = 0; pass <= 2; ++pass) {
        c.meta16 = pass;
        c.light16 = pass == 2;
        c.fences = {};
        c.meta_copies = c.meta_batches = 0;
        copies = 0;
        std::fill(gpu.begin(), gpu.end(), -5);
        @PACK@
        assert(packed == (pass && n_lay > 0));
        if (c.light16 && packed && c.bc_pin[n_lay] > c.bc_pin[0] && !c.light_map.rows) {
            size_t need = meta.words;
            for (int e = 0; e < nv; ++e) {
                int rows = b[e+1] - b[e];
                if (rows <= 16) need += rows;
            }
            assert(need > cpu.size());
        }
        auto check_light = [&](int first, const int* host, int n) {
            auto q = c.light_map.slice(first,first+n);
            assert(q.rows && q.q0 == 16*first);
            int live = 0;
            for (int e = 0; e < n; ++e)
                if (host[e+1]-host[e] <= 16)
                    for (int r = host[e]; r < host[e+1]; ++r) {
                        assert(live < q.count);
                        int word = q.rows[live++];
                        assert((word & 65535) == r && (word >> 16)-q.q0 == 16*e+r-host[e]);
                    }
            assert(live == q.count);
        };
        if (c.light_map.rows && resident) check_light(0, b.data(), resident);
        for (size_t i0=lb, i1; i0<le; i0=i1) {
            i1 = std::min({le, i0 + std::max<size_t>(1, R/2), (i0/R+1)*R});
            auto run_set = [&](int, Chunk&, auto&, const uint8_t* base, int, size_t stride,
                               const int* device, const int* host, int, int n, int, auto&,
                               const uint8_t** ph, const uint8_t** pd) {
                assert((ph == nullptr) == (pd == nullptr));
                if (c.light_map.rows) {
                    const int first = c.light_map.resident + int(host-c.bc_pin);
                    assert(first == resident + int(i0-lb));
                    check_light(first, host, n);
                    if (resident && i0 > lb && ph && c.light_map.prefix[resident] > 0 &&
                        c.light_map.prefix[first+n] > c.light_map.prefix[first]) ++mixed_batches;
                }
                trace[pass].push_back(n);
                trace[pass].push_back(ph != nullptr);
                for (int k = 0; k <= n; ++k) {
                    assert(device[k] == host[k]);
                    trace[pass].push_back(host[k]);
                    if (k == n) continue;
                    if (ph) assert(pd[k] == ph[k]);
                    const auto& it = fit(c, i0 + k);
                    assert(host[k] == b[it.v] && host[k+1] == b[it.v+1]);
                    const uint8_t* expected = it.reuse_from ? it.reuse_from : it.reuse_to;
                    if (!expected) expected = base + k*stride;
                    assert(expected == (ph ? ph[k] : base + k*stride));
                    trace[pass].push_back((uintptr_t) expected);
                }
                return true;
            };
            @BATCH@
        }
        if (pass) {
            assert(copies == (size_t)!trace[pass].empty());
            assert((size_t)c.meta_copies == copies);
            assert(c.meta_batches == c.fences.active_batches);
            if (pass == 1) new_dma += copies;
        } else old_dma += copies;
    }
    return trace[0] == trace[1] && trace[0] == trace[2];
}

int main() {
    for (int width : {1, 2, 3, 7, 8, 11, 12, 16, 31, 32, 63, 128})
        for (int n : {0, 1, 2, 3, 4, 17, 119, 384})
            for (int mode : {0, 1, 2}) {
                for (int rep = 0; rep < 4; ++rep) assert(compare(width, n, mode, 0));
                for (int resident : {n/2, std::min(n,40), std::max(0,n-1)})
                    assert(compare(width, n, mode, resident));
            }
    assert(mixed_batches > 0);
    assert(old_dma > 4*new_dma);
    // Fallback on short storage, empty ring, duplicate virtual slots or omitted picks.
    prompt::LayerMeta meta;
    alignas(8) int temp[16]{};
    uint8_t ring[32]{};
    Chunk::Item it[] = {{0, nullptr, nullptr, false}, {2, nullptr, nullptr, false}};
    auto at = [&](size_t i) { return it[i]; };
    // Repack the same descriptor across direct, indirect and rejected layers.
    uint8_t shadow[32]{};
    auto indirect = [&] {
        it[0].reuse_from = shadow;
        it[1].reuse_to = shadow + 16;
        assert(meta.pack(temp, 8, {0,1,1,3}, 0, 2, ring, 2, 16, at));
        assert(meta.pointer_offset == 4 && meta.words == 8);
        auto p = reinterpret_cast<const uint8_t**>(temp + meta.pointer_offset);
        assert(p[0] == shadow && p[1] == shadow + 16);
    };
    indirect();
    it[0].reuse_from = it[1].reuse_to = nullptr;
    assert(meta.pack(temp, 8, {0,1,1,3}, 0, 2, ring, 2, 16, at));
    assert(meta.pointer_offset == 0 && meta.words == 3);
    indirect();
    assert(!meta.pack(temp, 7, {0,1,1,3}, 0, 2, ring, 2, 16, at));
    assert(!meta.words && !meta.pointer_offset);
    indirect();
    assert(!meta.pack(temp, 8, {0,1,1,3}, 0, 2, ring, 0, 16, at));
    assert(!meta.words && !meta.pointer_offset);
    indirect();
    assert(!meta.pack(temp, 8, {0,1,2,3}, 0, 2, ring, 2, 16, at));
    assert(!meta.words && !meta.pointer_offset);
    it[1].v = 0;
    assert(!meta.pack(temp, 8, {0,1,1,3}, 0, 2, ring, 2, 16, at));
    Chunk c;
    int pin[] = {7, 2, 4}, dev[3]{}, s = 0;
    struct { int n_exp; int *vs_pin, *vs_dev; std::vector<int> vs_last; } l{3, pin, dev, {}};
    struct { int k; } wp;
    auto route = [&](bool enabled, int k, int v) {
        pin[2] = v;
        c.meta16 = enabled;
        wp.k = k;
        @MAP@
        assert(std::equal(pin, pin + 3, dev));
    };
    copies = 0;
    route(true, 0, 4);
    route(true, 1, 4);
    route(true, 2, 9);
    route(false, 0, 3);
    route(false, 1, 3);
    route(true, 0, 9);
    assert(copies == 5 && c.meta_slots == 3 && c.meta_layers == 4);
}
'''


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class TestMeta16(unittest.TestCase):
    def test_exact_stream_metadata(self):
        flags = ["-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="strata-meta16-") as tmp:
            path = Path(tmp) / "probe"
            subprocess.run([CXX, *flags, "-I", str(SOURCE), "-x", "c++", "-", "-o", str(path)],
                           input=harness(), text=True, check=True)
            subprocess.run([str(path)], timeout=30, check=True)


if __name__ == "__main__":
    unittest.main()
