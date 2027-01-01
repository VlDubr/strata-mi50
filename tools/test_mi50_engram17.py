#!/usr/bin/env python3
"""Host tests for the MI50 Engram compact row cache (DS4_MI50_EG17) and eg_issue/eg_finish.

Run in WSL with both compilers and UBSAN:
    CXX=g++ UBSAN=1 python3 tools/test_mi50_engram17.py
    CXX=clang++ UBSAN=1 python3 tools/test_mi50_engram17.py
Optional microbenchmark:
    ENG17_BENCH=1 CXX=g++ UBSAN=1 python3 tools/test_mi50_engram17.py -k microbenchmark
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine/src/dsv41_mi50"


def between(text, begin, end):
    start = text.index(begin)
    return text[start:text.index(end, start)]


def harness():
    model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
    issue_finish = between(model, "    void eg_issue(int64_t p0", "    void eg_stats()")
    return TEST.replace("@ISSUE_FINISH@", issue_finish)


TEST = r"""
#include "ds4_engram_io.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif
using namespace strata::ds4;

static void fill_pattern(uint8_t* p, size_t n, uint64_t seed) {
    for (size_t i = 0; i < n; ++i)
        p[i] = (uint8_t) ((seed * 131u + i * 29u + 17u) & 0xffu);
}
static bool match_pattern(const uint8_t* p, size_t n, uint64_t seed) {
    for (size_t i = 0; i < n; ++i)
        if (p[i] != (uint8_t) ((seed * 131u + i * 29u + 17u) & 0xffu)) return false;
    return true;
}
static void check_fill(const uint8_t* p, size_t n, uint8_t value) {
    for (size_t i = 0; i < n; ++i) assert(p[i] == value);
}
static uint8_t* put_fill(EgRowCache& c, uint64_t key) {
    uint8_t* p = c.put(key);
    assert(p != nullptr);
    fill_pattern(p, c.bytes(), key);
    return p;
}
static void check_hit(EgRowCache& c, uint64_t key) {
    const uint8_t* p = c.find(key);
    assert(p != nullptr);
    assert(match_pattern(p, c.bytes(), key));
}
#if defined(__linux__)
static long rss_kb() {
    std::FILE* f = std::fopen("/proc/self/statm", "r");
    long total = 0, resident = 0;
    if (f != nullptr) {
        if (std::fscanf(f, "%ld %ld", &total, &resident) != 2) resident = 0;
        std::fclose(f);
    }
    const long page = sysconf(_SC_PAGESIZE);
    return resident * (page > 0 ? page : 4096) / 1024;
}
#endif

static void select_tests() {
    unsetenv("DS4_MI50_EG17");
    assert(!eg17_requested());
    setenv("DS4_MI50_EG17", "0", 1);
    assert(!eg17_requested());
    setenv("DS4_MI50_EG17", "true", 1);
    assert(!eg17_requested());
    setenv("DS4_MI50_EG17", "11", 1);
    assert(!eg17_requested());
    setenv("DS4_MI50_EG17", "1", 1);
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    assert(eg17_requested());
    const std::vector<uint8_t> iq4{2, 2}, mixed{2, 1}, empty{};
    assert(eg_select_compact(true, true, iq4, 256));
    assert(!eg_select_compact(false, true, iq4, 256));
    assert(!eg_select_compact(true, false, iq4, 256));   // non-gfx906 falls back
    assert(!eg_select_compact(true, true, mixed, 256));  // mixed formats fall back
    assert(!eg_select_compact(true, true, empty, 256));
    assert(!eg_select_compact(true, true, iq4, 255));    // hd is not whole blocks of 32
    assert(eg_compact_row_bytes(256) == 144);
    assert(eg_compact_row_bytes(64) == 36);
    assert(eg_compact_row_bytes(255) == 0);
#else
    assert(!eg17_requested());   // not the gfx906 HIP build: the env is ignored
    assert(!eg_select_compact(false, true, std::vector<uint8_t>{2}, 256));
#endif
    unsetenv("DS4_MI50_EG17");
}

static void cache_tests() {
    {
#if defined(__linux__)
        const long before = rss_kb();
#endif
        EgRowCache c;
        c.init((size_t) ((2ull << 30) / 144), 144, true);
        assert(c.compact() && c.bytes() == 144);
        assert(c.capacity() == 14913080u);   // about 14.9M compact rows in 2 GiB
        assert(c.size() == 0 && c.find(0) == nullptr);
#if defined(__linux__)
        const long after = rss_kb();
        assert(after - before < 64 * 1024);   // no eager gigabyte allocation
#endif
        uint8_t* p = c.put(0);
        assert(p != nullptr);
        fill_pattern(p, 144, 0);
        check_hit(c, 0);
    }
    {
        EgRowCache c;
        c.init(4, 264);
        assert(!c.compact() && c.bytes() == 264 && c.capacity() == 4);
        put_fill(c, 0);
        check_hit(c, 0);
        put_fill(c, 7);
        check_hit(c, 7);
        assert(c.size() == 2);
    }
    {
        EgRowCache c;
        c.init(0, 144, true);
        assert(c.capacity() == 0 && c.size() == 0);
        assert(c.put(7) == nullptr && c.find(7) == nullptr);
    }
    {
        EgRowCache c;
        c.init(4, 0, true);
        assert(c.capacity() == 4);
        assert(c.put(1) == nullptr && c.find(1) == nullptr);
    }
    {
        EgRowCache c;
        c.init(1, 144, true);
        assert(c.capacity() == 1);
        put_fill(c, 0);   // key 0 is a real key, not an empty marker
        assert(c.size() == 1);
        check_hit(c, 0);
        put_fill(c, 1);
        assert(c.size() == 1 && c.find(0) == nullptr);
        check_hit(c, 1);
        put_fill(c, ~uint64_t{0});
        assert(c.find(1) == nullptr);
        check_hit(c, ~uint64_t{0});
    }
    {
        EgRowCache c;
        c.init(2, 144, true);
        put_fill(c, 10);
        put_fill(c, 20);
        check_hit(c, 10);   // slot 0 gets a second chance
        put_fill(c, 30);
        assert(c.find(20) == nullptr);
        check_hit(c, 10);
        check_hit(c, 30);
        put_fill(c, 40);
        assert(c.find(10) == nullptr);
        check_hit(c, 30);
        check_hit(c, 40);
    }
    {
        EgRowCache c;
        c.init(8, 144, true);   // 8 buckets
        std::vector<uint64_t> keys;
        for (uint64_t k = 0; keys.size() < 9; ++k)
            if ((EgRowCache::hash_key(k) & 7u) == 3u) keys.push_back(k);
        for (size_t i = 0; i < 8; ++i) put_fill(c, keys[i]);
        assert(c.size() == 8);
        for (size_t i = 0; i < 8; ++i) check_hit(c, keys[i]);
        assert(c.find(keys[8]) == nullptr);
        put_fill(c, keys[8]);
        assert(c.size() == 8 && c.find(keys[0]) == nullptr);
        for (size_t i = 1; i < 9; ++i) check_hit(c, keys[i]);
    }
    {
        EgRowCache c;
        c.init(4, 144, true);   // 4 buckets: unlink the middle of a chain
        std::vector<uint64_t> same;
        for (uint64_t k = 1000000; same.size() < 4; ++k)
            if ((EgRowCache::hash_key(k) & 3u) == 1u) same.push_back(k);
        uint64_t other = 0;
        for (uint64_t k = 2000000;; ++k)
            if ((EgRowCache::hash_key(k) & 3u) == 2u) {
                other = k;
                break;
            }
        put_fill(c, same[0]);   // slot 0
        put_fill(c, same[1]);   // slot 1, middle of the chain
        put_fill(c, same[2]);   // slot 2
        put_fill(c, other);     // slot 3
        check_hit(c, same[0]);
        check_hit(c, same[2]);
        put_fill(c, same[3]);   // evicts slot 1
        assert(c.find(same[1]) == nullptr);
        check_hit(c, same[0]);
        check_hit(c, same[2]);
        check_hit(c, same[3]);
        check_hit(c, other);
    }
    {
        EgRowCache c;
        c.init(2, 144, true);
        uint8_t* p = put_fill(c, 5);
        const uint8_t* q = c.find(5);
        assert(q == p);
        uint8_t* p2 = c.put(5);
        assert(p2 == p);   // existing key keeps its slot
        fill_pattern(p2, 144, 6);
        const uint8_t* p3 = c.find(5);
        assert(p3 != nullptr && match_pattern(p3, 144, 6));
        assert(c.size() == 1);
    }
    {
        EgRowCache c;
        c.init(64, 144, true);
        for (uint64_t i = 0; i < 64; ++i) put_fill(c, 1000 + i);
        assert(c.size() == 64);
        for (uint64_t i = 0; i < 64; ++i) check_hit(c, 1000 + i);
    }
    const size_t caps[] = {1, 2, 3, 5, 17};
    for (size_t cap : caps) {
        EgRowCache c;
        c.init(cap, 144, true);
        for (uint64_t i = 0; i < 200; ++i) {
            put_fill(c, i + 1);
            assert(c.size() == (i + 1 < cap ? i + 1 : cap));
            const uint8_t* p = c.find(i + 1);
            assert(p != nullptr && match_pattern(p, 144, i + 1));
        }
        size_t present = 0;
        for (uint64_t i = 0; i < 200; ++i) {
            const uint8_t* p = c.find(i + 1);
            if (p != nullptr) {
                assert(match_pattern(p, 144, i + 1));
                ++present;
            }
        }
        assert(present == c.size());
    }
}

static bool ds4_dbg(const char*) { return false; }
static uint8_t model_byte(uint64_t key, uint32_t j) {
    return (uint8_t) ((key * 1315423911ull) ^ (uint64_t) (j * 29u + 17u));
}
struct Tensor {
    int file = 0;
    uint64_t off = 0;
};
struct WinPlan {
    int64_t rpos[4]{};
    int rseq[4]{};
};

struct ModelHarness {
    struct Pack {
        int eg_ngram = 4, eg_heads = 8, eg_hd = 256;
        int64_t eg_pad = 99;
        std::vector<int64_t> eg_mult, eg_primes, eg_off;
        std::vector<std::string> names;
        std::vector<Tensor> tensors;
        const Tensor* get(const std::string& name) const {
            for (size_t i = 0; i < names.size(); ++i)
                if (names[i] == name) return &tensors[i];
            return nullptr;
        }
    } pk;
    struct G {
        std::vector<int> eg_layers{7};
    } g;
    std::vector<uint8_t> eg_fmt{2};
    EgRowCache eg_cache;
    bool eg_compact = false;
    std::mutex eg_cache_mu;
    std::vector<int32_t> ctoks;
    struct Seq {
        std::vector<int32_t> ctoks;
    };
    std::vector<Seq> sqs;
    uint8_t* h_eg = nullptr;
    size_t eg_cap = 16;
    std::atomic<int64_t> eg_rows_n{0}, eg_hits_n{0}, eg_reads_n{0}, eg_wait_ns{0}, eg_io_ns{0};
    struct FakeIo {
        std::vector<uint64_t> fail_keys;
        std::vector<EgRead> seen;
        void submit(EgBatch& b) {
            b.ok.assign(b.reads.size(), 0);
            b.post.store(0);
            b.t0 = now_ns();
            b.t1.store(b.t0);
            b.live = true;
            b.left.store(0);
            for (size_t i = 0; i < b.reads.size(); ++i) {
                const EgRead& r = b.reads[i];
                seen.push_back(r);
                bool fail = false;
                for (uint64_t k : fail_keys)
                    if (k == r.key) fail = true;
                if (fail) continue;
                for (uint32_t j = 0; j < r.n; ++j) r.dst[j] = model_byte(r.key, j);
                b.ok[i] = 1;
            }
        }
        void wait(EgBatch&) {}
    } eg_io;

    ModelHarness() {
        const int cols = (pk.eg_ngram - 1) * pk.eg_heads;
        pk.eg_mult = {1, 2, 3, 4};
        pk.eg_primes.assign((size_t) cols, 1);
        pk.eg_off.assign((size_t) cols, 0);
        for (int c = 0; c < cols; ++c) pk.eg_off[(size_t) c] = 1000 + c * 1000;
        pk.names.push_back("layers.7.engram.embed.weight");
        pk.tensors.push_back(Tensor{0, 65536});
        ctoks = {7, 11, 13};
    }
    void reset(bool compact, size_t cap = 64) {
        eg_compact = compact;
        eg_cache.init(cap, compact ? 144 : 264, compact);
        eg_fmt.assign(1, 2);
        g.eg_layers.assign(1, 7);
        pk.eg_hd = 256;
        const int cols = (pk.eg_ngram - 1) * pk.eg_heads;
        for (int c = 0; c < cols; ++c) pk.eg_off[(size_t) c] = 1000 + c * 1000;
        ctoks = {7, 11, 13};
        eg_io.fail_keys.clear();
        eg_io.seen.clear();
        eg_rows_n.store(0);
        eg_hits_n.store(0);
        eg_reads_n.store(0);
        eg_wait_ns.store(0);
        eg_io_ns.store(0);
    }
    uint64_t key_for(int c, int li = 0) const {
        const int cols = (pk.eg_ngram - 1) * pk.eg_heads;
        return (uint64_t) pk.eg_off[(size_t) li * cols + c] * 8 + (uint64_t) li;
    }
@ISSUE_FINISH@
};

static void model_tests() {
    const int cols = 24, hd = 256;
    const size_t per = (size_t) cols * (size_t) (hd + hd / 32);
    {
        ModelHarness h;
        h.reset(true, 64);
        std::vector<uint8_t> dst(per, 0xEE);
        EgBatch b;
        h.eg_issue(2, 1, 0, dst.data(), b);
        assert(b.reads.size() == (size_t) cols && b.dups.empty());
        for (int c = 0; c < cols; ++c) {
            const EgRead& r = b.reads[(size_t) c];
            assert(r.key == h.key_for(c));
            assert(r.n == 144);
            assert(r.file == 0);
            assert(r.off == 65536u + (uint64_t) h.pk.eg_off[(size_t) c] * 144u);
            assert(r.dst == dst.data() + (size_t) c * hd);
            assert(r.scales == dst.data() + (size_t) cols * hd + (size_t) c * (hd / 32));
        }
        assert(h.eg_cache.size() == 0);
        h.eg_finish(b);
        assert(h.eg_cache.size() == (size_t) cols && h.eg_cache.bytes() == 144);
        for (int c = 0; c < cols; ++c) {
            const uint64_t key = h.key_for(c);
            const uint8_t* p = h.eg_cache.find(key);
            assert(p != nullptr);
            for (uint32_t j = 0; j < 144; ++j) assert(p[j] == model_byte(key, j));
        }
        const int64_t hits0 = h.eg_hits_n.load(), reads0 = h.eg_reads_n.load();
        std::fill(dst.begin(), dst.end(), (uint8_t) 0xEE);
        b.clear();
        h.eg_issue(2, 1, 0, dst.data(), b);
        assert(b.reads.empty() && b.dups.empty());
        assert(h.eg_hits_n.load() - hits0 == (int64_t) cols);
        assert(h.eg_reads_n.load() == reads0);
        for (int c = 0; c < cols; ++c) {
            const uint64_t key = h.key_for(c);
            const uint8_t* rd = dst.data() + (size_t) c * hd;
            for (uint32_t j = 0; j < 144; ++j) assert(rd[j] == model_byte(key, j));
            check_fill(rd + 144, (size_t) (hd - 144), 0xEE);
        }
        check_fill(dst.data() + (size_t) cols * hd, (size_t) cols * (hd / 32), 0xEE);
    }
    {
        ModelHarness h;
        h.reset(true, 64);
        h.pk.eg_off[0] = 0;   // key 0
        std::vector<uint8_t> dst(per, 0xEE);
        EgBatch b;
        h.eg_issue(2, 1, 0, dst.data(), b);
        bool saw_zero = false;
        for (const EgRead& r : b.reads) saw_zero = saw_zero || r.key == 0;
        assert(saw_zero);
        h.eg_finish(b);
        assert(h.eg_cache.find(0) != nullptr);
        std::fill(dst.begin(), dst.end(), (uint8_t) 0xEE);
        b.clear();
        h.eg_issue(2, 1, 0, dst.data(), b);
        assert(b.reads.empty());
        for (uint32_t j = 0; j < 144; ++j) assert(dst[j] == model_byte(0, j));
        check_fill(dst.data() + 144, (size_t) (hd - 144), 0xEE);
    }
    {
        ModelHarness h;
        h.reset(true, 64);
        h.pk.eg_off[1] = h.pk.eg_off[0];   // duplicate key in the window
        std::vector<uint8_t> dst(per, 0xEE);
        EgBatch b;
        h.eg_issue(2, 1, 0, dst.data(), b);
        assert(b.reads.size() == (size_t) (cols - 1));
        assert(b.dups.size() == 1 && b.dups[0].first == 0);
        assert(b.dups[0].second.first == dst.data() + hd);
        assert(h.eg_rows_n.load() == cols);
        assert(h.eg_hits_n.load() == 1);
        assert(h.eg_reads_n.load() == cols - 1);
        const uint64_t key = h.key_for(0);
        h.eg_finish(b);
        assert(h.eg_cache.size() == (size_t) (cols - 1));
        for (int c = 0; c < 2; ++c) {
            const uint8_t* rd = dst.data() + (size_t) c * hd;
            for (uint32_t j = 0; j < 144; ++j) assert(rd[j] == model_byte(key, j));
            check_fill(rd + 144, (size_t) (hd - 144), 0xEE);
        }
        check_fill(dst.data() + (size_t) cols * hd, (size_t) cols * (hd / 32), 0xEE);
        std::fill(dst.begin(), dst.end(), (uint8_t) 0xEE);
        b.clear();
        h.eg_issue(2, 1, 0, dst.data(), b);
        assert(b.reads.empty() && b.dups.empty());
        for (int c = 0; c < 2; ++c) {
            const uint8_t* rd = dst.data() + (size_t) c * hd;
            for (uint32_t j = 0; j < 144; ++j) assert(rd[j] == model_byte(key, j));
            check_fill(rd + 144, (size_t) (hd - 144), 0xEE);
        }
    }
    {
        ModelHarness h;
        h.reset(true, 64);
        h.pk.eg_off[1] = h.pk.eg_off[0];
        const uint64_t key = h.key_for(0);
        h.eg_io.fail_keys.push_back(key);
        std::vector<uint8_t> dst(per, 0xEE);
        EgBatch b;
        h.eg_issue(2, 1, 0, dst.data(), b);
        assert(b.reads.size() == (size_t) (cols - 1) && b.dups.size() == 1);
        h.eg_finish(b);
        assert(h.eg_cache.find(key) == nullptr);   // a failed read is not cached
        assert(h.eg_cache.size() == (size_t) (cols - 2));
        for (int c = 0; c < 2; ++c) check_fill(dst.data() + (size_t) c * hd, (size_t) hd, 0);
        check_fill(dst.data() + (size_t) cols * hd, (size_t) 2 * (hd / 32), 0);
        assert(h.eg_cache.find(h.key_for(2)) != nullptr);
    }
    {
        ModelHarness h;
        h.reset(true, 4);   // small cache: evictions during a window
        std::vector<uint8_t> dst(per, 0xEE);
        for (int round = 0; round < 2; ++round) {
            std::fill(dst.begin(), dst.end(), (uint8_t) 0xEE);
            EgBatch b;
            h.eg_issue(2, 1, 0, dst.data(), b);
            h.eg_finish(b);
            assert(h.eg_cache.size() == 4);
            for (int c = 0; c < cols; ++c) {
                const uint8_t* rd = dst.data() + (size_t) c * hd;
                for (uint32_t j = 0; j < 144; ++j) assert(rd[j] == model_byte(h.key_for(c), j));
            }
        }
    }
    {
        ModelHarness h;
        h.reset(false, 64);   // legacy layout unchanged
        std::vector<uint8_t> dst(per, 0xEE);
        EgBatch b;
        h.eg_issue(2, 1, 0, dst.data(), b);
        assert(b.reads.size() == (size_t) cols);
        for (const EgRead& r : b.reads) assert(r.n == 144);
        h.eg_finish(b);
        assert(h.eg_cache.size() == (size_t) cols && h.eg_cache.bytes() == 264);
        for (int c = 0; c < cols; ++c) {
            const uint64_t key = h.key_for(c);
            const uint8_t* p = h.eg_cache.find(key);
            assert(p != nullptr);
            for (uint32_t j = 0; j < 144; ++j) assert(p[j] == model_byte(key, j));
            check_fill(p + 144, 112, 0xEE);
            check_fill(p + 256, 8, 0xEE);
        }
        std::fill(dst.begin(), dst.end(), (uint8_t) 0xDD);
        b.clear();
        h.eg_issue(2, 1, 0, dst.data(), b);
        assert(b.reads.empty());
        for (int c = 0; c < cols; ++c) {
            const uint8_t* rd = dst.data() + (size_t) c * hd;
            for (uint32_t j = 0; j < 144; ++j) assert(rd[j] == model_byte(h.key_for(c), j));
            check_fill(rd + 144, 112, 0xEE);   // legacy hit copies hd bytes
        }
        check_fill(dst.data() + (size_t) cols * hd, (size_t) cols * (hd / 32), 0xEE);
    }
}

static void bench() {
    const size_t cap = 1u << 20;
    const size_t entries = 1u << 18;
    const size_t ops = 4u << 20;
    EgRowCache c;
    c.init(cap, 144, true);
    uint64_t s = 0x123456789abcdef0ull;
    const auto next = [&] {
        s += 0x9e3779b97f4a7c15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    };
    std::vector<uint64_t> keys(entries);
    for (size_t i = 0; i < entries; ++i) keys[i] = next();
    for (size_t i = 0; i < entries; ++i) {
        uint8_t* p = c.put(keys[i]);
        assert(p != nullptr);
        std::memset(p, (int) (i & 0xff), 144);
    }
    const int64_t t0 = now_ns();
    size_t hits = 0;
    for (size_t i = 0; i < ops; ++i)
        if (c.find(keys[next() % entries]) != nullptr) ++hits;
    const int64_t t1 = now_ns();
    std::printf("eng17 bench compact: entries=%zu cap=%zu lookups=%zu hits=%zu ns/lookup=%.2f\n", entries, c.capacity(), ops,
                hits, (double) (t1 - t0) / (double) ops);
    assert(hits == ops);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
        bench();
        return 0;
    }
    cache_tests();
    select_tests();
    model_tests();
    return 0;
}
"""


class Engram17Test(unittest.TestCase):
    def run_probe(self, options=(), args=()):
        compiler = os.environ.get("CXX", "c++")
        if os.name == "nt" or shutil.which(compiler) is None:
            self.skipTest("POSIX C++17 compiler required")
        flags = ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread", f"-I{SRC}"]
        if os.environ.get("UBSAN") == "1":
            flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        with tempfile.TemporaryDirectory(prefix="strata-eng17-") as tmp:
            exe = Path(tmp) / "probe"
            subprocess.run([compiler, *flags, *options, "-x", "c++", "-", "-o", str(exe)],
                           input=harness(), text=True, check=True)
            result = subprocess.run([str(exe), *args], cwd=tmp, timeout=300, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            return result.stdout

    def test_cache_model_and_selection(self):
        for options in ([], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]):
            with self.subTest(options=options):
                self.run_probe(options)

    def test_cache_init_order_and_fmt_guard(self):
        model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
        fmt_check = model.index("if (fmt == 2 && pk.eg_hd % 32 != 0)")
        push = model.index("eg_fmt.push_back((uint8_t) fmt);", fmt_check)
        select = model.index("eg_select_compact(want_compact", push)
        init = model.index("eg_cache.init((size_t) ((mb << 20) / cached_row)", select)
        self.assertLess(fmt_check, push)
        self.assertLess(push, select)
        self.assertLess(select, init)
        self.assertIn("eg_compact_row_bytes(pk.eg_hd)", model[select:init])

    @unittest.skipUnless(os.environ.get("ENG17_BENCH") == "1", "set ENG17_BENCH=1 for the optional microbenchmark")
    def test_microbenchmark(self):
        out = self.run_probe((), ("bench",))
        self.assertIn("eng17 bench compact", out)
        print(out.strip())


if __name__ == "__main__":
    unittest.main()
