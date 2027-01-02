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
            .replace("@TAIL@", between("            const size_t next = c.n_dma + 1;", "            if (it.stage >= 0) CK(cudaEventRecord"))
            .replace("@READY@", between("                if (!last_item.resident_batch)", "                if (c.trace_fences)"))
            .replace("@PLAN@", between("    static uint8_t* prompt_at(", "    void flow_push("))
            .replace("@FILL@", between("                ++c.fills;", "                if (!c.prompt_direct)")))


TEST = r'''
#include "ds4_prompt_reuse.hpp"
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>
#include <cstdlib>
#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
#if defined(__linux__)
#include "ds4_prompt_gate.hpp"
#endif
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
    bool meta16 = false, trace_fences = true;
    int ring_n = 8;
    std::vector<uint8_t> free_head = std::vector<uint8_t>(8);
    std::vector<int> ring_fill = std::vector<int>(8);
    struct { uint64_t early = 0, early_bytes = 0; unsigned reason17[10]{}; } fences;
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
static std::vector<std::pair<uint8_t*,uint8_t>> pending;
static int reject = -1;
static void drain() {
    for (auto [dst,value] : pending) *dst=value;
    pending.clear();
}
static int cudaStreamSynchronize(int stream) {
    syncs.push_back(stream);
    if (stream == 2) drain();
    return 0;
}
static int cudaMemcpyAsync(uint8_t* dst, const uint8_t* src, size_t n, int, int stream) {
    if (fail || (int) pending.size() == reject) return 1;
    if (stream == 2) {
        assert(n == 1);
        pending.emplace_back(dst,*src);
        return 0;
    }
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

#if defined(__linux__)
    // Execute the real producer's tail classification and consumer's wait.
    bool consume(size_t width) {
        const size_t R = c.ring_n, end = c.base + c.items.size(), i1=c.n_comp+width;
        c.spec_begin=end; // flow_spec advanced to the next layer
        auto cudaEventRecord=[](int& ev,int stream) {
            assert(stream==2); ev=1+(int)pending.size(); return 0;
        };
        auto cudaStreamWaitEvent=[](int stream,int ev,int) {
            assert(stream==1 && ev==1+(int)pending.size()); drain(); return 0;
        };
        while (c.n_dma<i1) {
            auto& it=fit(c,c.n_dma);
            const size_t r=c.n_dma%R;
@TAIL@
            ++c.n_dma;
        }
        const int s=devs[0].st;
        const auto& last_item=fit(c,i1-1);
@READY@
        return true;
    }

    void early(int phase, int count, unsigned hits, int stop=0) {
        auto& l=L[0];
        c.meta16=true; c.spec_k=1;
        c.base=8; c.spec_begin=c.n_comp=c.n_dma=c.n_read=8+phase;
        for(int i=0;i<phase;++i)c.items.emplace_back();
        std::vector<int> b(385);
        auto guest=[&](int e,int j){
            l.reuse.admit(e,j); *prompt_at(l,j)=weight(e); ++c.fills;
        };
        for(int j=0;j<2;++j){
            guest(stop==4 && j==0 ? 192 : 238+j,j);
            ++b[l.n_main-l.prompt_slots+j+1];
        }
        for(int i=0;i<count;++i){
            add(1,192+i);
            b[193+i]=stop==3?1:2;
            if(hits&(1u<<i)) guest(192+i,i+2);
        }
        std::partial_sum(b.begin(),b.end(),b.begin());
        c.fl_T[1]=b.back();
        const int n=std::min({count,4,8-phase});
        // Independent oracle. Run the normal work partition and stop
        // before any resident portion can read even the first borrowed home.
        int until=0;
        for(int p=0;p<count;){
            const int start=p;
            while(p<count && p-start<4 && (p==start || (p+phase)%8))++p;
            if(((hits>>start)&((1u<<(p-start))-1))!=((1u<<(p-start))-1)){until=p;break;}
            if((l.pv_n*p)/count > l.n_main-l.prompt_slots)break;
        }
        const bool ok=until>0;
        PromptGate gate(1);
        std::function<void()> park=[] {}, empty;
        auto allows=[&]{
            const auto v=early_restore17(devs[0],c,l,1,b);
            return v==First17 || v==Later17;
        };
        assert(allows()==ok);
        if(ok){
            for(const char* v : {"","01","1 ","+1","2","true"}) {
                setenv("DS4_MI50_EARLY_RESTORE17",v,1);assert(!allows());
            }
            unsetenv("DS4_MI50_EARLY_RESTORE17"); assert(!allows());
            setenv("DS4_MI50_EARLY_RESTORE17","1",1);
            auto refuses=[&](auto& field,auto v){auto old=field;field=v;assert(!allows());field=old;};
            refuses(active_prompt_gate,&gate);refuses(active_prompt_park,&park);
            active_prompt_gate=&gate;active_prompt_park=&empty;assert(!allows());
            active_prompt_park=&park;assert(allows());
            refuses(c.reuse_after,1);refuses(c.n_spec,1);refuses(c.fills,0);
            refuses(c.direct,true);refuses(c.lm,true);refuses(c.borrow,true);
            refuses(c.bounds_ready,false);refuses(c.n_dma,c.n_comp+1);
            refuses(c.ring_n,6);refuses(c.flow15,false);refuses(c.meta16,false);
            refuses(c.spec_k,0);refuses(c.cs,devs[0].st);
            refuses(c.items[phase].stage,0); refuses(c.items[phase].direct,true);
            refuses(c.items[phase].reuse_from,l.vram_base);
            refuses(c.items[phase].v,384);refuses(b[193],b[192]);
            auto slots=c.free_head;c.free_head.clear();assert(!allows());c.free_head=slots;
            auto lengths=c.fl_T;c.fl_T.resize(2);assert(!allows());c.fl_T=lengths;
        }
        syncs.clear();
        if(stop==2)reject=1;
        bool planned=prompt_plan(devs[0],c,l,1,b,err);
        reject=-1;
        active_prompt_park=nullptr;active_prompt_gate=nullptr;
        assert(syncs.empty() && planned==(stop!=2));
        if(stop==2){
            assert(l.reuse.owner(0)==238 && l.reuse.owner(1)<0 && pending.size()==1);
        } else {
            assert(l.reuse.owner(0)<0 && l.reuse.owner(1)<0);
            assert(pending.size()==(ok?2u:0u) && c.fences.early==pending.size());
            assert(c.fences.early_bytes==pending.size());
            assert(c.fences.reason17[ok?(until==n?First17:Later17):NoWait17]==2);
            if(stop==3) {
                for(int j=0;j<l.prompt_slots;++j) assert(l.reuse.owner(j)<0);
                assert(!pending.empty());
            }
            if(!stop || stop==4){
                for(auto& it:c.items) if(it.k==1) issue(it);
                if(n){
                    for(int done=0; done<(ok?until:n);){
                        const int width=std::min({count-done,4,8-(phase+done)%8});
                        assert(consume(width));
                        c.n_comp+=width;
                        done+=width;
                        if(!pending.empty())assert(l.pv_n*done/count<=l.n_main-l.prompt_slots);
                    }
                }
                assert(pending.empty() && syncs.empty());
                for(int j=0;j<2;++j)assert(*prompt_at(l,j)==j+1);
            }
        }
        // A cancelled plan may have admitted empty slots before any DMA was issued.
        size_t unissued=0;
        if(stop==1) for(auto& it:c.items) unissued+=it.reuse_to!=nullptr;
        finish(unissued);
        assert(pending.empty());
    }
#endif

    void issue(Chunk::Item& it) {
        if (it.reuse_from) assert(!it.reuse_to && *it.reuse_from == weight(it.e));
        if (it.reuse_to) {
            *it.reuse_to = weight(it.e);
@FILL@
        }
    }

    void finish(size_t unissued = 0) {
        syncs.clear();
        assert(prompt_finish(err));
        assert((syncs == std::vector<int>{c.cs, devs[0].st, devs[0].st}));
        for (int j = 0; j < L[0].prompt_slots; ++j) {
            assert(L[0].reuse.owner(j) == -1);
            assert(*prompt_at(L[0], j) == j + 1);
        }
        assert(c.fills + unissued == c.restores + c.evictions17);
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
#if defined(__linux__)
    setenv("DS4_MI50_EARLY_RESTORE17","1",1);
    for(int r=0;r<8;++r) for(int n=0;n<=6;++n)
        for(unsigned bits=0;bits<(1u<<n);++bits)Trial().early(r,n,bits);
    for(int stop : {1,2,3})Trial().early(7,3,0,stop);
    Trial().early(0,3,0,4); // the guest of a restored home is also routed
    unsetenv("DS4_MI50_EARLY_RESTORE17");
#endif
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
