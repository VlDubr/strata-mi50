#!/usr/bin/env python3
"""Host unit and integration tests for the opt-in MI50 clean snapshot RAM cache."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


CXX = os.environ.get('CXX', 'c++')
SRC = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50'


def harness(enable_mflashkv=True):
    source = (SRC / 'ds4_main.cpp').read_text(encoding='utf-8')

    def between(first, after):
        start = source.index(first)
        return source[start:source.index(after, start)]

    slot_struct = between('struct Slot {', 'const std::string slot_identity =')
    slot_drop = between('const auto slot_drop = [&](size_t i) -> bool {', 'const auto slot_count =')
    slot_take = between('const auto slot_take =', '// SHARED STARTS (#607):')
    proof = between('enum class SsdVerify', '#endif')
    scan = between('if (slot_max > 0) {\n        std::error_code ec;\n        std::filesystem::create_directories(slot_dir, ec);',
                   '// READY precedes the optional slot scan.')
    define = '#define STRATA_ENABLE_MFLASHKV 1\n' if enable_mflashkv else '#undef STRATA_ENABLE_MFLASHKV\n'
    return (define + TEST.replace('@SLOTS@', slot_struct)
                          .replace('@PROOF@', proof)
                          .replace('@SCAN@', scan)
                          .replace('@DROP@', slot_drop)
                          .replace('@TAKE@', slot_take))


TEST = r'''
#include "ds4_save16.hpp"
#include "ds4_slot_ram17.hpp"
#include "ds4_slot_warm17.hpp"
#include "ds4_slotmeta.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace strata::core {
inline constexpr uint64_t kMFlashPageBytes = 4096;
struct MFlashExtent {
    uint64_t first_page = 0;
    uint64_t page_count = 0;
};
struct MFlashKvStore {
    static inline uint64_t checksum_calls = 0;
    uint64_t read_calls = 0;
    uint64_t release_calls = 0;
    bool fail_read = false;
    std::map<uint64_t, std::vector<uint8_t>> blobs;
    std::set<uint64_t> reserved;
    int page_calls = 0;
    uint64_t fault = UINT64_MAX;
    int transport() const { return 1; }
    uint64_t total_pages() const { return 100000; }
    bool reserve_exact(MFlashExtent ext, std::string&) { return reserved.insert(ext.first_page).second; }
    bool pin_extent(MFlashExtent ext, std::string&) { reserved.insert(ext.first_page); return true; }
    bool read_pages(MFlashExtent ext, uint64_t offset, uint64_t count, void* dst, std::string& err) {
        ++page_calls;
        assert((uintptr_t) dst % 4096 == 0 && count <= 1024 && offset + count <= ext.page_count);
        if (ext.first_page == fault) { err = "I/O fault"; return false; }
        const auto& b = blobs.at(ext.first_page);
        assert(offset * 4096 < b.size());
        std::memset(dst, 0x9e, count * 4096);
        std::memcpy(dst, b.data() + offset * 4096, std::min<size_t>(b.size() - offset * 4096, count * 4096));
        return true;
    }

    static uint64_t fnv1a64(const void* data, size_t len) {
        ++checksum_calls;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < len; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
        return h;
    }

    bool read_blob(const MFlashExtent& ext, uint64_t exact_bytes, std::vector<uint8_t>& out, std::string& err) {
        ++read_calls;
        if (fail_read) {
            err = "injected read error";
            return false;
        }
        auto it = blobs.find(ext.first_page);
        if (it == blobs.end()) {
            err = "missing extent";
            return false;
        }
        out = it->second;
        if (out.size() != exact_bytes) {
            // Let caller validate size mismatch just like production.
            return true;
        }
        return true;
    }

    void release(const MFlashExtent&) {
        ++release_calls;
    }
};
}  // namespace strata::core
#ifdef STRATA_ENABLE_MFLASHKV
@PROOF@
#endif

// Small host-only fakes for production slot_drop / slot_take verification.
struct FakeModel {
    bool fail_load = false;
    bool fail_dev_err = false;
    bool fail_restore = false;
    int load_calls = 0;
    int restore_calls = 0;
    int reset_calls = 0;
    const uint8_t* last_ptr = nullptr;
    size_t last_size = 0;
    int64_t cur_pos = 0;

    bool slot_load(const uint8_t* data, size_t bytes, int64_t n_pos, std::string& err, bool* device_err = nullptr) {
        ++load_calls;
        last_ptr = data;
        last_size = bytes;
        if (device_err) *device_err = false;
        if (fail_load) {
            if (device_err) *device_err = fail_dev_err;
            err = fail_dev_err ? "gpu error" : "bad slot";
            return false;
        }
        cur_pos = n_pos;
        return true;
    }
    bool slot_load_at(const uint8_t* data, size_t bytes, int64_t n_pos, std::string& err, bool* device_err,
                      int64_t target, bool& restore_failed) {
        restore_failed = false;
        if (!slot_load(data, bytes, n_pos, err, device_err)) return false;
        restore_failed = target < n_pos && !restore(target);
        return !restore_failed;
    }
    bool restore(int64_t p) {
        ++restore_calls;
        if (fail_restore) return false;
        cur_pos = p;
        return true;
    }
    int64_t pos() const { return cur_pos; }
};

static strata::ds4::slotmeta::Ssd make_ssd(uint64_t first, const std::vector<uint8_t>& blob) {
    strata::ds4::slotmeta::Ssd sd;
    sd.first_page = first;
    sd.page_count = (blob.size() + 4095) / 4096;
    if (sd.page_count == 0) sd.page_count = 1;
    sd.blob_bytes = blob.size();
    sd.checksum = strata::core::MFlashKvStore::fnv1a64(blob.data(), blob.size());
    sd.transport = 1;
    strata::ds4::slotmeta::set_uuid(sd, "01234567-89ab-cdef-0123-456789abcdef");
    return sd;
}

static void write_file(const fs::path& p, const std::vector<uint8_t>& data) {
    fs::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        assert(f.is_open());
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        assert(f.good());
    }
    fs::rename(tmp, p);
}

static void test_unit_cache() {
    using namespace strata::ds4::slot_ram17;

    {
        auto padded = std::make_shared<std::vector<uint8_t>>(17, 0x7d);
        padded->reserve(4096);
        Key key;
        key.path = "slot-padded.bin";
        key.is_ssd = true;
        key.ssd = make_ssd(8, *padded);
        Cache small(padded->capacity() - 1);
        assert(!small.put(key, padded) && small.used_bytes() == 0);
        Cache exact(padded->capacity());
        assert(exact.put(key, padded) && exact.used_bytes() == padded->capacity());
        assert(exact.find(key)->size() == 17);
    }

    // Budget parsing
    assert(read_budget(nullptr) == 0);
    assert(read_budget("") == 0);
    assert(read_budget("0") == 0);
    assert(read_budget("-1") == 0);
    assert(read_budget("+8") == 0);
    assert(read_budget(" 8") == 0);
    assert(read_budget("32MB") == 0);
    assert(read_budget("32 ") == 0);
    assert(read_budget("17592186044416") == 0);
    assert(read_budget("18446744073709551616") == 0);
    assert(read_budget("2048") == (uint64_t{2048} << 20));

    // Extent overlap (including UINT64_MAX boundary)
    assert(!extents_overlap(0, 0, 0, 4));
    assert(!extents_overlap(0, 4, 4, 4));
    assert(extents_overlap(0, 4, 3, 2));
    assert(extents_overlap(10, 10, 12, 2));
    assert(extents_overlap(UINT64_MAX - 2, 2, UINT64_MAX - 1, 2));
    assert(!extents_overlap(UINT64_MAX - 3, 2, UINT64_MAX - 1, 2));

    // Token hash sensitivity
    assert(token_hash({1, 2, 3}) == token_hash({1, 2, 3}));
    assert(token_hash({1, 2, 3}) != token_hash({1, 3, 2}));
    assert(token_hash({1, 2, 3}) != token_hash({1, 2, 3, 0}));

    // Disabled cache
    {
        Cache off(0);
        assert(!off.enabled());
        auto b = std::make_shared<std::vector<uint8_t>>(16, 7);
        Key k;
        k.path = "a.bin";
        k.is_ssd = true;
        k.ssd = make_ssd(1, *b);
        k.whole_len = 4;
        k.tokens_hash = token_hash({1, 2, 3, 4});
        assert(!off.put(k, b));
        assert(!off.find(k));
        assert(off.size() == 0 && off.used_bytes() == 0);
    }

    // LRU byte-bounded eviction, hit promotion, zero-copy pointer identity
    {
        Cache c(30, 10);
        auto mk = [](const std::string& path, uint64_t page, size_t sz, uint8_t fill) {
            auto b = std::make_shared<std::vector<uint8_t>>(sz, fill);
            Key k;
            k.path = path;
            k.is_ssd = true;
            k.ssd = make_ssd(page, *b);
            k.whole_len = 2;
            k.tokens_hash = token_hash({(int32_t) page, 1});
            return std::make_pair(k, b);
        };
        auto [k1, b1] = mk("s1.bin", 1, 10, 1);
        auto [k2, b2] = mk("s2.bin", 2, 10, 2);
        auto [k3, b3] = mk("s3.bin", 3, 10, 3);
        auto [k4, b4] = mk("s4.bin", 4, 10, 4);
        assert(c.put(k1, b1));
        assert(c.put(k2, b2));
        assert(c.put(k3, b3));
        assert(c.used_bytes() == 30 && c.size() == 3);
        // Promote s1 -> s2 becomes LRU.
        auto h1 = c.find(k1);
        assert(h1 && h1->data() == b1->data());
        // Insert s4 -> evicts s2.
        assert(c.put(k4, b4));
        assert(c.size() == 3 && c.used_bytes() == 30 && c.stats().evictions == 1);
        assert(!c.find(k2));
        assert(c.find(k1) && c.find(k3) && c.find(k4));

        // Oversized entry bypasses without evicting working set.
        auto [kbig, bbig] = mk("big.bin", 10, 31, 9);
        assert(!c.put(kbig, bbig));
        assert(c.stats().bypassed == 1);
        assert(c.size() == 3 && c.used_bytes() == 30);

        // Replacing an existing path with an oversized entry still invalidates old entry.
        auto [k1_big, b1_big] = mk("s1.bin", 20, 31, 8);
        assert(!c.put(k1_big, b1_big));
        assert(!c.find(k1));
        assert(c.size() == 2 && c.used_bytes() == 20);

        // Mismatch on checksum / uuid / page / tokens_hash invalidates stale entry.
        Key bad = k3;
        bad.ssd.checksum ^= 1;
        assert(!c.find(bad));
        assert(c.size() == 1 && c.used_bytes() == 10);

        // Overlapping SSD extent invalidation across a different path.
        auto [k5, b5] = mk("s5.bin", 100, 10, 5);
        assert(c.put(k5, b5));
        assert(c.size() == 2);
        c.invalidate_ssd("other.bin", 100, 1);
        assert(c.size() == 1);
        assert(!c.find(k5));
        assert(c.find(k4));
    }

    // max_entries metadata cap
    {
        Cache c(1024, 2);
        for (int i = 1; i <= 4; ++i) {
            auto b = std::make_shared<std::vector<uint8_t>>(8, (uint8_t) i);
            Key k;
            k.path = "m" + std::to_string(i) + ".bin";
            k.is_ssd = true;
            k.ssd = make_ssd((uint64_t) i, *b);
            k.whole_len = 1;
            k.tokens_hash = (uint64_t) i;
            assert(c.put(k, b));
        }
        assert(c.size() == 2 && c.used_bytes() == 16 && c.stats().evictions == 2);
    }

    // FileSig change detection (replace / resize / delete)
    {
        fs::path tmp = fs::temp_directory_path() / ("strata-ram17-unit-" + std::to_string(::getpid()));
        fs::remove_all(tmp);
        fs::create_directories(tmp);
        fs::path f = tmp / "slot-1.bin";
        auto d1 = std::make_shared<std::vector<uint8_t>>(16, 0xaa);
        write_file(f, *d1);
        FileSig s1 = stat_file(f.string());
        assert(s1.valid && s1.size == 16);

        Cache c(1024, 8);
        Key k;
        k.path = f.string();
        k.is_ssd = false;
        k.file_sig = s1;
        k.whole_len = 3;
        k.tokens_hash = token_hash({1, 2, 3});
        assert(c.put(k, d1));
        assert(c.find(k));

        // Atomic rename replacement changes inode -> invalidates stale cache.
        auto d2 = std::vector<uint8_t>(16, 0xbb);
        write_file(f, d2);
        FileSig s2 = stat_file(f.string());
        assert(s2.valid && s2 != s1);
        Key k2 = k;
        k2.file_sig = s2;
        assert(!c.find(k2));
        assert(c.size() == 0);

        // Deleted file -> !valid -> invalidates stale entry.
        auto d2p = std::make_shared<std::vector<uint8_t>>(d2);
        assert(c.put(k2, d2p));
        fs::remove(f);
        Key k3 = k;
        k3.file_sig = stat_file(f.string());
        assert(!k3.file_sig.valid);
        assert(!c.find(k3));
        assert(c.size() == 0);
        fs::remove_all(tmp);
    }
}

static void test_production_paths(const fs::path& dir) {
    FakeModel m;
    std::unique_ptr<strata::core::MFlashKvStore> kv_store = std::make_unique<strata::core::MFlashKvStore>();
    strata::ds4::save16::Spill spill;
    const int slot_max = 8;
    const auto check_gpu_clean = [&] {};
    const auto reset_or_die = [&] { ++m.reset_calls; };
    const auto meta_of = [](const std::string& bin) { return bin.substr(0, bin.size() - 4) + ".meta"; };
    std::string last_note;
    const auto note = [&](const std::string& msg) { last_note = msg; };

    @SLOTS@
    (void) slot_seq;
    strata::ds4::slot_ram17::Cache slot_read_cache(1024, 16);
    @DROP@
    @TAKE@

    // Helper to reset fake checksum counter cleanly
    auto reset_io_counters = [&] {
        strata::core::MFlashKvStore::checksum_calls = 0;
        kv_store->read_calls = 0;
        m.load_calls = 0;
        m.restore_calls = 0;
        m.reset_calls = 0;
    };

    bool whole = false;
#ifdef STRATA_ENABLE_MFLASHKV
    // 1. SSD miss -> hit -> zero-copy -> drop invalidation
    std::vector<uint8_t> blob1(64, 0x11);
    auto sd1 = make_ssd(10, blob1);
    kv_store->blobs[10] = blob1;
    std::string p1 = (dir / "slot-1.bin").string();
    write_file(meta_of(p1), {1});
    slots.push_back({{1, 2, 3, 4}, p1, blob1.size(), ++slot_clock, nullptr, {2}, sd1});

    reset_io_counters();
    assert(slot_take({1, 2, 3, 4, 99}, 1, whole) == 4 && whole);
    assert(kv_store->read_calls == 1);
    assert(strata::core::MFlashKvStore::checksum_calls == 1);
    assert(slot_read_cache.size() == 1 && slot_read_cache.stats().inserts == 1);
    const uint8_t* cached_ptr = m.last_ptr;
    assert(last_note.find("the SSD store") != std::string::npos);

    // Hit skips SSD read and checksum, and reuses exact buffer pointer (zero copy).
    reset_io_counters();
    assert(slot_take({1, 2, 3, 4, 99}, 1, whole) == 4 && whole);
    assert(kv_store->read_calls == 0);
    assert(strata::core::MFlashKvStore::checksum_calls == 0);
    assert(m.last_ptr == cached_ptr);
    assert(slot_read_cache.stats().hits == 1);
    assert(last_note.find("clean RAM cache") != std::string::npos);

    // 2. Partial restore failure invalidates cached entry without dropping slot.
    m.fail_restore = true;
    reset_io_counters();
    assert(slot_take({1, 2, 99}, 1, whole) == 0);
    assert(m.restore_calls == 1 && m.reset_calls == 1);
    assert(slots.size() == 1);
    assert(slot_read_cache.size() == 0);
    m.fail_restore = false;

    // Partial restore failure on miss does NOT insert into cache.
    m.fail_restore = true;
    reset_io_counters();
    assert(slot_take({1, 2, 99}, 1, whole) == 0);
    assert(kv_store->read_calls == 1 && slot_read_cache.size() == 0);
    m.fail_restore = false;

    // Re-populate cache for next checks.
    assert(slot_take({1, 2, 3, 4, 99}, 1, whole) == 4);
    assert(slot_read_cache.size() == 1);

    // 3. device_err on hit keeps slot but invalidates cache entry.
    m.fail_load = true;
    m.fail_dev_err = true;
    reset_io_counters();
    assert(slot_take({1, 2, 3, 4, 99}, 1, whole) == 0);
    assert(slots.size() == 1 && slot_read_cache.size() == 0);
    // device_err on miss keeps slot and does NOT cache.
    assert(slot_take({1, 2, 3, 4, 99}, 1, whole) == 0);
    assert(slots.size() == 1 && slot_read_cache.size() == 0);
    m.fail_load = false;
    m.fail_dev_err = false;

    // Re-populate cache.
    assert(slot_take({1, 2, 3, 4, 99}, 1, whole) == 4);
    assert(slot_read_cache.size() == 1);

    // 4. kv_store == nullptr fails closed AND invalidates cache entry.
    auto saved_store = std::move(kv_store);
    assert(slot_take({1, 2, 3, 4, 99}, 1, whole) == 0);
    assert(slots.size() == 1 && slot_read_cache.size() == 0);
    kv_store = std::move(saved_store);

    // 5. Dirty RAM precedence: never touches clean cache and wins tie in order.
    assert(slot_take({1, 2, 3, 4, 99}, 1, whole) == 4);
    assert(slot_read_cache.size() == 1);
    auto dirty_buf = std::make_shared<std::vector<uint8_t>>(64, 0xdd);
    slots.push_back({{1, 2, 3, 4}, "", dirty_buf->size(), ++slot_clock, dirty_buf, {2}, {}});
    reset_io_counters();
    const uint64_t hits_before = slot_read_cache.stats().hits;
    assert(slot_take({1, 2, 3, 4, 99}, 1, whole) == 4);
    assert(m.last_ptr == dirty_buf->data());
    assert(kv_store->read_calls == 0);
    assert(slot_read_cache.stats().hits == hits_before);
    // Remove dirty RAM slot.
    slots.pop_back();

    // 6. Background Spill worker calling slot_drop invalidates clean cache cleanly.
    assert(slot_read_cache.size() == 1);
    assert(spill.start(7, 0, [&](size_t idx) { return slot_drop(idx); }));
    // Replay fast-return does not touch slots/cache while worker runs.
    assert(slot_take({1, 2, 3, 4, 99}, 4, whole) == 0 && !whole);
    spill.drain();
    assert(slots.empty() && slot_read_cache.size() == 0);

    // 7. Corrupt SSD checksum drops slot and never caches.
    std::vector<uint8_t> blob2(64, 0x22);
    auto sd2 = make_ssd(20, blob2);
    sd2.checksum ^= 0xff;
    kv_store->blobs[20] = blob2;
    std::string p2 = (dir / "slot-2.bin").string();
    write_file(meta_of(p2), {1});
    slots.push_back({{5, 6, 7, 8}, p2, blob2.size(), ++slot_clock, nullptr, {}, sd2});
    assert(slot_take({5, 6, 7, 8, 99}, 1, whole) == 0);
    assert(slots.empty() && slot_read_cache.size() == 0);

    // 7b. SSD read error keeps slot, invalidates any cached entry, and does not cache.
    std::vector<uint8_t> blob3(64, 0x33);
    auto sd3 = make_ssd(30, blob3);
    kv_store->blobs[30] = blob3;
    std::string p3 = (dir / "slot-3.bin").string();
    write_file(meta_of(p3), {1});
    slots.push_back({{9, 10, 11, 12}, p3, blob3.size(), ++slot_clock, nullptr, {}, sd3});
    kv_store->fail_read = true;
    assert(slot_take({9, 10, 11, 12, 99}, 1, whole) == 0);
    assert(slots.size() == 1 && slot_read_cache.size() == 0);
    kv_store->fail_read = false;

    // 7c. Non-device slot_load failure on miss drops slot and never caches.
    m.fail_load = true;
    m.fail_dev_err = false;
    assert(slot_take({9, 10, 11, 12, 99}, 1, whole) == 0);
    assert(slots.empty() && slot_read_cache.size() == 0);
    m.fail_load = false;

    // 7d. Non-device slot_load failure on hit drops slot and invalidates cache.
    std::string p4 = (dir / "slot-4.bin").string();
    write_file(meta_of(p4), {1});
    slots.push_back({{9, 10, 11, 12}, p4, blob3.size(), ++slot_clock, nullptr, {}, sd3});
    assert(slot_take({9, 10, 11, 12, 99}, 1, whole) == 4);
    assert(slot_read_cache.size() == 1);
    m.fail_load = true;
    m.fail_dev_err = false;
    assert(slot_take({9, 10, 11, 12, 99}, 1, whole) == 0);
    assert(slots.empty() && slot_read_cache.size() == 0);
    m.fail_load = false;
#else
    (void) kv_store;
    (void) reset_io_counters;
    (void) whole;
#endif

    // 7e. Plain .bin file truncation invalidates stale entry and re-reads.
    std::string pft = (dir / "slot-trunc.bin").string();
    std::vector<uint8_t> ft1(48, 0x55);
    write_file(pft, ft1);
    write_file(meta_of(pft), {1});
    slots.push_back({{20, 21, 22, 23}, pft, ft1.size(), ++slot_clock, nullptr, {}, {}});
    assert(slot_take({20, 21, 22, 23, 99}, 1, whole) == 4);
    assert(slot_read_cache.size() == 1 && m.last_size == 48);
    std::vector<uint8_t> ft2(24, 0x66);
    write_file(pft, ft2);
    assert(slot_take({20, 21, 22, 23, 99}, 1, whole) == 4);
    assert(m.last_size == 24 && m.last_ptr[0] == 0x66 && slot_read_cache.size() == 1);
    assert(slot_drop(0));
    assert(slots.empty() && slot_read_cache.size() == 0);

    // 8. Plain .bin file slot: miss -> hit -> file replaced -> re-read -> deleted -> invalidated.
    std::string pf = (dir / "slot-file.bin").string();
    std::vector<uint8_t> f1(48, 0x33);
    write_file(pf, f1);
    write_file(meta_of(pf), {1});
    slots.push_back({{10, 11, 12, 13}, pf, f1.size(), ++slot_clock, nullptr, {}, {}});
    assert(slot_take({10, 11, 12, 13, 99}, 1, whole) == 4);
    assert(slot_read_cache.size() == 1);
    const uint8_t* fptr1 = m.last_ptr;
    assert(fptr1[0] == 0x33);
    // Hit returns exact cached buffer.
    assert(slot_take({10, 11, 12, 13, 99}, 1, whole) == 4);
    assert(m.last_ptr == fptr1);
    assert(last_note.find("the folder (clean RAM cache)") != std::string::npos);
    // Replace file atomically -> invalidates old cache and loads new bytes.
    std::vector<uint8_t> f2(48, 0x44);
    write_file(pf, f2);
    assert(slot_take({10, 11, 12, 13, 99}, 1, whole) == 4);
    assert(m.last_ptr[0] == 0x44);
    assert(slot_read_cache.size() == 1);
    // Delete file -> invalidates cache and drops slot.
    fs::remove(pf);
    assert(slot_take({10, 11, 12, 13, 99}, 1, whole) == 0);
    assert(slots.empty() && slot_read_cache.size() == 0);
}

static void test_disabled_cache_paths(const fs::path& dir) {
    FakeModel m;
    std::unique_ptr<strata::core::MFlashKvStore> kv_store = std::make_unique<strata::core::MFlashKvStore>();
    strata::ds4::save16::Spill spill;
    const int slot_max = 8;
    const auto check_gpu_clean = [&] {};
    const auto reset_or_die = [&] { ++m.reset_calls; };
    const auto meta_of = [](const std::string& bin) { return bin.substr(0, bin.size() - 4) + ".meta"; };
    std::string last_note;
    const auto note = [&](const std::string& msg) { last_note = msg; };

    @SLOTS@
    (void) slot_seq;
    strata::ds4::slot_ram17::Cache slot_read_cache(0);
    @DROP@
    @TAKE@

    bool whole = false;
#ifdef STRATA_ENABLE_MFLASHKV
    std::vector<uint8_t> blob(64, 0x77);
    auto sd = make_ssd(50, blob);
    kv_store->blobs[50] = blob;
    std::string ps = (dir / "slot-off.bin").string();
    write_file(meta_of(ps), {1});
    slots.push_back({{30, 31, 32, 33}, ps, blob.size(), ++slot_clock, nullptr, {}, sd});
    kv_store->read_calls = 0;
    strata::core::MFlashKvStore::checksum_calls = 0;
    assert(slot_take({30, 31, 32, 33, 99}, 1, whole) == 4);
    assert(slot_take({30, 31, 32, 33, 99}, 1, whole) == 4);
    assert(kv_store->read_calls == 2);
    assert(strata::core::MFlashKvStore::checksum_calls == 2);
    assert(slot_read_cache.size() == 0);
    assert(last_note.find("clean RAM cache") == std::string::npos);
#else
    (void) dir;
    (void) kv_store;
    (void) slot_take;
    (void) slot_drop;
    (void) meta_of;
    (void) whole;
#endif
}

#ifdef STRATA_ENABLE_MFLASHKV
static void test_startup(const fs::path& slot_dir, bool enabled, bool full = false) {
    using namespace strata::ds4;
    fs::create_directories(slot_dir);
    int slot_max = 8, slot_days = 7;
    bool ssd_store_open = true, ssd_alloc_blocked = false;
    @SLOTS@
    (void) slot_seq;
    auto kv_store = std::make_unique<strata::core::MFlashKvStore>();
    std::string kv_store_uuid = "01234567-89ab-cdef-0123-456789abcdef";
    constexpr size_t big = (4u << 20) + 77;
    slot_ram17::Cache slot_read_cache(big + (full ? 2048 : 128));
    const auto now = fs::file_time_type::clock::now();
    const auto gb = [](uint64_t n) { return std::to_string(n); };
    const auto note = [](const std::string&) {};
    const auto slot_trim = [](const std::string&) {};
    const auto slot_age_days = [&](auto t) { return std::chrono::duration<double>(now - t).count() / 86400.; };
    const auto meta_of = [](const std::string& p) { return p.substr(0, p.size() - 4) + ".meta"; };
    const auto meta_read = [](const auto& p, auto& t, auto& n, auto& c, auto* sd, bool* er = nullptr) {
        return slotmeta::read(p, "model", 262144, t, n, c, sd, er);
    };
    auto add = [&](int id, int first, int age, size_t n, bool other = false) {
        auto& payload = kv_store->blobs[first];
        payload.assign(n, (uint8_t) first);
        auto sd = make_ssd(first, payload);
        if (other) sd.uuid[0] = 'a';
        const auto file = slot_dir / ("slot-" + std::to_string(id) + ".meta");
        assert(slotmeta::write(file.string(), "model", {id, 1, 2, 3}, n, {}, &sd));
        fs::last_write_time(file, now - std::chrono::seconds(age));
    };
    add(1, 1, 200, 150);
    add(2, 2, 100, 128);
    add(3, 10, 0, big);
    add(4, 2010, 60, 200);
    add(5, 2020, 1, 2, true);
    add(6, 2030, 300, 20);
    add(7, 2030, 301, 20);
    add(8, 2050, 400, 20);
    add(9, 2060, 401, 20);
    add(10, 2070, 8 * 86400, 20);
    kv_store->blobs[2050][0] ^= 1;
    kv_store->fault = 2060;
    setenv("DS4_MI50_SLOT_WARM17", enabled ? "1" : "0", 1);
    @SCAN@
    assert(!ssd_alloc_blocked && slots.size() == 4 && kv_store->page_calls == 10);
    assert(!kv_store->read_calls && !fs::exists(slot_dir / "slot-8.meta"));
    assert(fs::exists(slot_dir / "slot-5.meta") && fs::exists(slot_dir / "slot-9.meta"));
    assert(!fs::exists(slot_dir / "slot-10.meta"));
    assert(slot_read_cache.size() == (enabled ? (full ? 4 : 2) : 0));
    assert(slot_read_cache.used_bytes() == (enabled ? big + 128 + (full ? 350 : 0) : 0));
    for (const Slot& s : slots) {
        auto b = slot_read_cache.find(slot_ram17::ssd_key(s.path, s.ssd, s.tokens));
        assert(bool(b) == (enabled && (full || s.tokens[0] == 2 || s.tokens[0] == 3)));
        if (b) assert(*b == kv_store->blobs[s.ssd.first_page]);
        const auto& original = kv_store->blobs[s.ssd.first_page];
        auto identical = [&](const auto& data) {
            return slot_ram17::redundant(slot_read_cache, s, s.tokens, s.cks, data, meta_read);
        };
        assert(identical(original) == bool(b));
        if (!b) continue;
        auto modified = original;
        modified.back() ^= 1;
        assert(!identical(modified));
        assert(!slot_ram17::redundant(slot_read_cache, s, s.tokens, {2}, original, meta_read));
        assert(!slot_ram17::redundant(slot_read_cache, s, {99,1,2,3}, s.cks, original, meta_read));
        auto stale = s.ssd;
        ++stale.first_page;
        assert(slotmeta::write(meta_of(s.path), "model", s.tokens, s.bytes, s.cks, &stale));
        assert(!identical(original));
        fs::remove(meta_of(s.path));
        assert(!identical(original));
    }
    unsetenv("DS4_MI50_SLOT_WARM17");
}
#endif

int main() {
    test_unit_cache();
    fs::path tmp = fs::temp_directory_path() / ("strata-ram17-int-" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    test_production_paths(tmp);
    test_disabled_cache_paths(tmp);
#ifdef STRATA_ENABLE_MFLASHKV
    test_startup(tmp / "on", true);
    test_startup(tmp / "all", true, true);
    test_startup(tmp / "off", false);
#endif
    fs::remove_all(tmp);
    return 0;
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class SlotRam17Test(unittest.TestCase):
    def _run_variant(self, enable_mflashkv, pipe=False):
        flags = ['-std=c++17', '-O1', '-Wall', '-Wextra', '-Werror', '-pthread', '-I', str(SRC)]
        if os.environ.get('UBSAN') == '1':
            flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
        with tempfile.TemporaryDirectory(prefix='strata-ram17-') as tmp:
            binary = Path(tmp) / ('slot_ram17_ssd' if enable_mflashkv else 'slot_ram17_file')
            program = harness(enable_mflashkv)
            if pipe:
                flags += ['-DSTRATA_USE_HIP', '-DSTRATA_EXPERIMENTAL_GFX906']
                program = 'namespace strata::core {enum MFlashTransport { FileDirect=1 };}\n' + program
            subprocess.run([CXX, *flags, '-x', 'c++', '-', '-o', str(binary)],
                           input=program, text=True, check=True)
            result = subprocess.run([str(binary)], cwd=tmp, timeout=20, check=True, capture_output=True,
                                    env=dict(os.environ, DS4_MI50_SLOT_PIPE17='1'), text=True)
            self.assertEqual('pipe17 enabled' in result.stderr, pipe)

    def test_clean_read_cache_ssd(self):
        self._run_variant(True)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux gfx906 gate')
    def test_clean_read_cache_ssd_pipe(self):
        self._run_variant(True, pipe=True)

    def test_clean_read_cache_no_mflashkv(self):
        self._run_variant(False)


if __name__ == '__main__':
    unittest.main()
