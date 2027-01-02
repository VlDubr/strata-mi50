#!/usr/bin/env python3
"""Replay the MI50 guest replacement planner and cancellation drain on a CPU."""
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

    def between(first, after):
        start = src.index(first)
        return src[start:src.index(after, start)]

    return (TEST.replace("@ITEM@", between("    struct Item {\n        int il = 0, k = 0", "    bool flow = false;"))
            .replace("@FIT@", between("    static Chunk::Item& fit(", "\n"))
            .replace("@PLAN@", between("    static uint8_t* prompt_at(", "    void flow_push("))
            .replace("@FILL@", between("                ++c.fills;", "                if (!c.prompt_direct)")))


TEST = r'''
#include "ds4_prompt_reuse.hpp"
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>
#include <numeric>
#include <random>
#include <string>
using namespace strata::ds4;
using cudaStream_t = int;
enum { cudaMemcpyHostToDevice = 1 };
#define CK(expr) do { if ((expr)) { err = "failed"; return false; } } while (0)

struct Chunk {
@ITEM@
    std::deque<Item> items;
    int spec_il = 0, spec_k = 0, n_spec = 0, fl_yoco = -1, reuse_after = 0, cs = 2;
    bool flow15 = true, flow = true, prompt_direct = true, reuse_enabled = true, evict17 = true;
    bool bounds_ready = true, direct = false, borrow = false, lm = false;
    std::vector<int> fl_T = std::vector<int>(43), fl_layers{0};
    size_t base = 0, n_comp = 0, n_read = 0, n_dma = 0, spec_begin = 0;
    uint64_t wire = 0, copies = 0, fills = 0, restores = 0, evictions17 = 0;
};
struct Dev { int id = 0, st = 1; };
struct Layer {
    int il = 0, n_main = 192, n_slots = 192, pv_n = 192, n_exp = 384, k_exp = 1, prompt_slots, nm = 1;
    size_t blob = 1;
    bool mtp = false, planned17 = false;
    // Distinct originals and unique guest IDs. Ownership is checked separately.
    uint8_t raw[192] = {}, shadow[80] = {};
    uint8_t *vram_base = raw, *prompt_shadow = shadow;
    int vs[384], *vs_pin = vs;
    std::vector<int> host_list;
    prompt::Reuse reuse;

    explicit Layer(int cap) : prompt_slots(cap), host_list(192) {
        std::iota(vs, vs + 384, 0);
        std::iota(host_list.begin(), host_list.end(), 192);
        std::iota(shadow, shadow + cap, 1);
        std::memcpy(raw + 192 - cap, shadow, cap);
        reuse.reset(384, cap);
    }
};
static std::vector<int> syncs;
static bool fail;
static int cudaSetDevice(int) { return 0; }
static int cudaStreamSynchronize(int stream) { syncs.push_back(stream); return 0; }
static int cudaMemcpyAsync(uint8_t* dst, const uint8_t* src, size_t n, int, int) {
    if (fail) return 1;
    std::memcpy(dst, src, n);
    return 0;
}
static uint8_t weight(int e) { return uint8_t(e - 192 + 50); }

struct Trial {
    Chunk c;
    Dev devs[1];
    std::vector<Chunk*> chunks{&c};
    Layer L[1];
    std::string err;
    explicit Trial(int cap = 48) : L{Layer(cap)} {}
@FIT@
@PLAN@
    void add(int k, int e) {
        auto& it = c.items.emplace_back();
        it.k = k;
        it.v = L[0].vs_pin[e];
        it.e = e;
        for (auto& p : it.src) p = L[0].shadow;
    }

    void issue(Chunk::Item& it) {
        if (it.reuse_from) assert(!it.reuse_to && *it.reuse_from == weight(it.e));
        if (it.reuse_to) {
            *it.reuse_to = weight(it.e);
@FILL@
        }
    }

    void finish() {
        syncs.clear();
        assert(prompt_finish(err));
        assert((syncs == std::vector<int>{c.cs, devs[0].st, devs[0].st}));
        for (int j = 0; j < L[0].prompt_slots; ++j) {
            assert(L[0].reuse.owner(j) == -1);
            assert(*prompt_at(L[0], j) == j + 1);
        }
        assert(c.fills == c.restores + c.evictions17);
    }

    void replay(bool enabled, unsigned seed, bool planned = false) {
        L[0].planned17 = planned;
        Layer& l = L[0];
        const int cap = l.prompt_slots;
        c.evict17 = enabled;
        std::mt19937 rng(seed);
        // Independent assignment oracle, using only row counts and prior history.
        std::vector<int> owner(cap, -1), heat(384), seen(384);
        uint64_t evictions = 0, fills = 0;
        for (int k = 0; k < 43; ++k) {
            c.spec_begin = c.n_comp = c.n_read = c.n_dma = c.items.size();
            c.spec_k = k;
            std::vector<int> b(385), rows(384);
            for (int e = 0; e < 384; ++e) {
                rows[e] = rng() % 100 < (e < 192 ? 7u : 33u) ? 1 + rng() % 12 : 0;
                if (e >= 192 && rows[e]) add(k, e);
                b[e + 1] = b[e] + rows[e];
            }
            c.fl_T[k] = b.back();
            assert(prompt_plan(devs[0], c, l, k, b, err));
            std::vector<int> spare;
            std::vector<std::pair<int, int>> victims, offers;
            for (int j = cap - 1; j >= 0; --j) {
                if (rows[192 - cap + j]) {
                    owner[j] = -1;
                    assert(*prompt_at(l, j) == j + 1);
                } else if (owner[j] < 0) spare.push_back(j);
                else if (enabled && (cap == 48 || l.planned17) && !rows[owner[j]]) victims.emplace_back(heat[owner[j]], j);
            }
            std::sort(victims.begin(), victims.end());
            for (auto v : victims) spare.push_back(v.second);
            for (int e = 192; e < 384; ++e) {
                if (k < 41 && rows[e] && (rows[e] >= 2 || seen[e]) &&
                    std::find(owner.begin(), owner.end(), e) == owner.end())
                    offers.emplace_back(-2 * heat[e] - std::min(rows[e], 8), e);
                heat[e] = heat[e] / 2 + (rows[e] ? 8 : 0);
                seen[e] |= rows[e] > 0;
            }
            std::sort(offers.begin(), offers.end());
            for (size_t i = 0; i < std::min(spare.size(), offers.size()); ++i) {
                evictions += owner[spare[i]] >= 0;
                owner[spare[i]] = offers[i].second;
                ++fills;
            }
            for (size_t i = c.spec_begin; i < c.items.size(); ++i) issue(c.items[i]);
            for (int j = 0; j < cap; ++j) {
                assert(l.reuse.owner(j) == owner[j]);
                if (owner[j] >= 0) assert(*prompt_at(l, j) == weight(owner[j]));
            }
            assert(c.evictions17 == evictions && c.fills == fills);
        }
        assert((evictions > 0) == (enabled && (cap == 48 || l.planned17)));
        finish();
    }

    void cancel(bool issued, bool malformed) {
        Layer& l = L[0];
        for (int j = 0; j < 48; ++j) {
            l.reuse.admit(192 + j, j);
            *prompt_at(l, j) = weight(192 + j);
            ++c.fills;
        }
        // Guest 193 is speculative and unpicked. Guest 192 is active at
        // virtual slot 300. Neither can be replaced even with zero heat.
        std::swap(l.vs[192], l.vs[193]);
        std::swap(l.vs[192], l.vs[300]);
        std::swap(l.vs[194], l.vs[301]);
        c.n_spec = c.n_read = c.n_dma = 1;
        add(0, 193);
        add(0, 192);
        add(0, 344);
        std::vector<int> b(385);
        for (int v = 0; v < 384; ++v) b[v + 1] = b[v] + 2 * (v == 300 || v == 344);
        c.fl_T[0] = 4;
        auto check = [&]() {
            std::vector<int> idle;
            return prompt_idle17(c, l, 0, b, 1, 3, idle);
        };
        assert(check());
        for (bool* p : {&c.flow15, &c.prompt_direct, &c.bounds_ready, &c.direct, &c.borrow,
                        &c.lm, &c.reuse_enabled, &l.mtp, &c.items[2].direct}) {
            *p = !*p;
            assert(!check());
            *p = !*p;
        }
        c.items[1].stage = 0; assert(!check()); c.items[1].stage = -1;
        c.n_read = 2; assert(!check()); c.n_read = 1;
        b.pop_back(); assert(!check()); b.push_back(4);
        b[3] = 3; assert(!check()); b[3] = 0;
        c.items[0].reuse_from = l.raw; assert(!check()); c.items[0].reuse_from = nullptr;
        l.vs[239] = 384; assert(!check()); l.vs[239] = 239;
        // Even without a corresponding queue item, a positive virtual
        // range alone must protect a guest.
        std::fill(b.begin() + 302, b.begin() + 345, 3);
        std::vector<int> idle;
        assert(prompt_idle17(c, l, 0, b, 1, 3, idle));
        assert(std::find(idle.begin(), idle.end(), 2) == idle.end());
        std::fill(b.begin() + 302, b.begin() + 345, 2);
        if (malformed) ++b.back();
        assert(prompt_plan(devs[0], c, l, 0, b, err));
        assert(!c.items[0].reuse_from && !c.items[0].reuse_to);
        assert(c.items[1].reuse_from == prompt_at(l, 0));
        assert(l.reuse.owner(0) == 192 && l.reuse.owner(1) == 193);
        assert(l.reuse.owner(2) == (malformed ? 194 : 344));
        assert(c.items[2].evict17 == !malformed);
        assert(c.items[2].reuse_to == (malformed ? nullptr : prompt_at(l, 2)));
        issue(c.items[1]);
        if (issued) issue(c.items[2]);
        assert(*prompt_at(l, 2) == weight(issued && !malformed ? 344 : 194));
        // A failed restore must retain ownership for a second drain.
        fail = true;
        assert(!prompt_finish(err) && l.reuse.owner(0) == 192);
        fail = false;
        finish();
    }
};

int main() {
    for (unsigned seed = 0; seed < 8; ++seed) {
        Trial().replay(true, seed);
        Trial().replay(false, seed);
        Trial(40).replay(true, seed);
        for (int n : {24, 40, 56, 64, 80}) Trial(n).replay(true, seed, true);
    }
    for (bool issued : {false, true})
        for (bool malformed : {false, true}) Trial().cancel(issued, malformed);
}
'''


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class Evict17Test(unittest.TestCase):
    def test_guest_lifetimes(self):
        flags = ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="strata-evict17-") as tmp:
            binary = Path(tmp) / "evict17"
            subprocess.run([CXX, *flags, "-I", str(SOURCE), "-x", "c++", "-", "-o", str(binary)],
                           input=harness(), text=True, check=True)
            subprocess.run([str(binary)], cwd=tmp, timeout=30, check=True)


if __name__ == "__main__":
    unittest.main()
