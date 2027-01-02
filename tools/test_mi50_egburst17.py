#!/usr/bin/env python3
"""Offline compact Engram growth, pressure and CLOCK checks. No GPU or model.

CXX=g++ UBSAN=1 python3 tools/test_mi50_egburst17.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_egburst17.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


CPP = r"""
#include "ds4_engram_io.hpp"
#include <cassert>
#include <set>
#include <stdexcept>
#include <sys/mman.h>

static std::atomic<int> fail_at{0};
static std::atomic<int> live{0};

static void* fake_map(void* addr, size_t len, int prot, int flags, int fd, off_t offset) {
    if (fail_at && --fail_at == 0) return MAP_FAILED;
    void* page = ::mmap(addr, len, prot, flags, fd, offset);
    assert(page != MAP_FAILED);
    ++live;
    return page;
}
static int fake_release(void* addr, size_t len) {
    int result = ::munmap(addr, len);
    assert(!result);
    --live;
    return result;
}
#include "ds4_egburst17.hpp"

using namespace strata::ds4;
using E = EgBurst17;
constexpr uint64_t GiB = 1ull << 30;
static_assert(E::block == 4096 && E::base % E::block == 3640 && E::limit % E::block == 3185);

static std::unordered_map<std::string,std::string> files;
static std::string read_file(const std::string& path) {
    auto it = files.find(path);
    return it == files.end() ? "" : it->second;
}
@RAM@

struct Startup {
    struct Pack { bool gguf = true; int eg_layers = 2, eg_hd = 256; } pk;
    bool eg_compact = true;
    EgRowCache eg_cache;
    std::mutex eg_cache_mu;
    std::unique_ptr<EgBurst17> eg_burst17;
    void arm() {
@START@
    }
};

static void startup() {
    Startup m;
    assert(!setenv("DS4_MI50_EGBURST17", "1", 1));
    m.eg_cache.init(E::base, 144, true);
    m.pk.gguf = false;
    m.arm();
    assert(!m.eg_burst17);
    m.pk.gguf = true;
    m.pk.eg_layers = 1;
    m.arm();
    assert(!m.eg_burst17);
    m.pk.eg_layers = 2;
    m.pk.eg_hd = 128;
    m.arm();
    assert(!m.eg_burst17);
    m.pk.eg_hd = 256;
    m.arm();
    assert(m.eg_burst17 && m.eg_cache.capacity() == E::base);
}

static void pressure() {
    const std::string self = "/proc/self/cgroup", root = "/sys/fs/cgroup";
    files[self] = "0::/\n";
    files["/proc/meminfo"] = "MemAvailable: 20971520 kB\n";
    for (std::string prefix : {root, root+"/a", root+"/a/b"}) {
        files[prefix+"/memory.max"] = files[prefix+"/memory.high"] = "max\n";
        files[prefix+"/memory.current"] = "1073741824\n";
        files[prefix+"/memory.swap.current"] = "0\n";
    }
    auto sample = [] { return E::room(ram_avail(true), read_file); };
    assert(sample() == 20*GiB);
    assert(!E::room(UINT64_MAX, read_file) && !E::room(0, read_file));
    assert(!E::room(20*GiB, [](const std::string&) -> std::string { throw std::bad_alloc(); }));
    for (std::string key : {"/memory.max", "/memory.current", "/memory.high", "/memory.swap.current"}) {
        auto original = files[root+key];
        for (auto bad : {"", "-1\n", "0x0\n", "2G\n", "18446744073709551616\n", "max ?", "12"}) {
            files[root+key] = bad;
            assert(!sample());
        }
        files[root+key] = original;
    }
    files[root+"/memory.swap.current"] = "4096\n";
    assert(!sample());
    files[root+"/memory.swap.current"] = "0\n";
    files[self] = "0::/a/b\n";
    files[root+"/a/memory.max"] = std::to_string(18*GiB)+"\n";
    assert(sample() == 17*GiB);
    files[root+"/memory.high"] = std::to_string(14*GiB)+"\n";
    assert(sample() == 13*GiB);
    files[root+"/a/b/memory.high"] = "1\n";
    assert(!sample());
    files[root+"/a/b/memory.high"] = "max\n";
    for (auto bad : {"", "0::/../a\n", "5:memory:/\n", "0::/a\n0::/\n", "0::/a"}) {
        files[self] = bad;
        assert(!sample());
    }
    files[self] = "0::/\n";
    files.erase("/proc/meminfo");
    assert(!sample());
}

static uint8_t expected(uint64_t key, int i) {
    return uint8_t((key >> ((i % 8) * 8)) ^ unsigned(i*31));
}
static void check_row(const uint8_t* row, uint64_t key) {
    assert(row);
    for (int i = 0; i < 144; ++i) assert(row[i] == expected(key, i));
}
static void put(EgRowCache& cache, uint64_t key) {
    auto* p = cache.put(key);
    assert(p);
    for (int i = 0; i < 144; ++i) p[i] = expected(key, i);
}
static void fill(EgRowCache& cache, uint64_t first = 0) {
    while (cache.size() < cache.capacity()) put(cache, first++);
}
static void verify(EgRowCache& cache) {
    const auto selected = cache.warm_slots17(SIZE_MAX);
    assert(selected.size() == cache.size());
    std::set<uint64_t> seen;
    const uint8_t* data = nullptr;
    uint64_t k = 0;
    for (auto s : selected) {
        assert(cache.warm_row17(s, k, data) && seen.insert(k).second);
        check_row(data, k);
        assert(cache.find(k) == data);
        assert(cache.put(k) == data);
    }
    assert(!cache.warm_row17((uint32_t)cache.size(), k, data));
    assert(cache.size() == selected.size());
}
static void boundaries() {
    EgRowCache cache, staged;
    cache.init(E::base, 144, true);
    staged.init(E::base, 144, true);
    put(staged, 0);
    put(staged, UINT64_MAX);
    cache = std::move(staged);
    assert(!E::grow(cache));
    fill(cache, 1);
    auto before = cache.warm_slots17(100);
    for (int fail : {1, 2}) {
        fail_at = fail;
        assert(!E::grow(cache) && cache.capacity() == E::base && !live);
        assert(cache.warm_slots17(100) == before);
        verify(cache);
        before = cache.warm_slots17(100);
    }
    assert(E::grow(cache) && cache.capacity() == 2*E::block && live == 2);
    assert(cache.warm_slots17(100) == before);
    verify(cache);
    assert(!E::grow(cache));
    fill(cache, E::base);
    assert(E::grow(cache));
    assert(E::trim(cache) == 0 && live == 2);
    assert(E::grow(cache));
    put(cache, 55555);
    assert(E::trim(cache) == 1 && !cache.find(55555));
    assert(E::grow(cache));
    fill(cache, 100000);
    assert(E::grow(cache) && cache.capacity() == E::limit);
    fill(cache, 200000);
    assert(!E::grow(cache));
    verify(cache);
    // Every reference bit was set. Move the CLOCK hand into the top block
    // and remove it before the next replacement.
    for (size_t j = 0; j < 3*E::block+5; ++j) put(cache, 300000+j);
    assert(E::trim(cache) == E::limit % E::block);
    put(cache, 400000);
    check_row(cache.find(400000), 400000);
    assert(E::trim(cache) == E::block);
    assert(E::trim(cache) == 2*E::block-E::base);
    assert(cache.capacity() == E::base && cache.size() == E::base && !E::trim(cache));
    verify(cache);
    for (int i = 0; i < 3; ++i) {
        assert(E::grow(cache));
        fill(cache, 500000 + 10000*i);
        verify(cache);
        assert(E::trim(cache) > 0);
        verify(cache);
    }
    // Move again after growth and reinitialize. The original owner must
    // neither release the moved pages nor retain any stale CLOCK links.
    staged = std::move(cache);
    verify(staged);
    staged.init(E::base, 144, true);
    assert(!live);
}

template<class Predicate> static void eventually(Predicate done) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(6);
    while (!done()) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

static void controller() {
    std::mutex mu;
    EgRowCache c;
    std::atomic<uint64_t> available{UINT64_MAX};
    std::atomic<int> calls{0};
    auto probe = [&] {
        std::lock_guard<std::mutex> guard(mu);  // sampling must not hold eg_cache_mu
        ++calls;
        return available.load();
    };
    c.init(E::base, 144, true);
    unsetenv("DS4_MI50_EGBURST17");
    assert(!E::start(c, mu, true, probe));
    for (auto v : {"", "0", "01", "yes", "1x"}) {
        assert(!setenv("DS4_MI50_EGBURST17", v, 1));
        assert(!E::start(c, mu, true, probe));
    }
    assert(!setenv("DS4_MI50_EGBURST17", "1", 1));
    assert(!E::start(c, mu, false, probe));
    c.init(E::base, 144, false);
    assert(!E::start(c, mu, true, probe));
    c.init(E::base+1, 144, true);
    assert(!E::start(c, mu, true, probe));
    c.init(E::base, 256, true);
    assert(!E::start(c, mu, true, probe));
    c.init(E::base, 144, true);
    auto owner = E::start(c, mu, true, probe);
    assert(owner);
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    assert(!calls);
    {
        std::lock_guard<std::mutex> guard(mu);
        fill(c);
    }
    eventually([&] { return calls.load() > 0; });
    available = E::grow_at - 1;
    eventually([&] { return calls.load() > 1; });
    auto capacity = [&] { std::lock_guard<std::mutex> guard(mu); return c.capacity(); };
    assert(capacity() == E::base);
    available = E::grow_at;
    uint64_t k = 1000000;
    eventually([&] {
        std::lock_guard<std::mutex> guard(mu);
        while (c.size() < c.capacity()) put(c, k++);
        check_row(c.find(0), 0);
        return c.capacity() == E::limit;
    });
    available = E::shrink_below;
    int prior = calls;
    eventually([&] { return calls.load() >= prior+2; });
    assert(capacity() == E::limit);
    // Concurrent ingress can fill the active tail while the controller
    // retires it. Copy each hit before releasing the model's cache mutex.
    std::atomic<bool> stop{false};
    std::atomic<size_t> checked{0};
    std::thread ingress([&] {
        uint64_t key = 5000000;
        while (!stop.load()) {
            {
                std::lock_guard<std::mutex> guard(mu);
                for (int i = 0; i < 32; ++i, ++key) {
                    put(c, key);
                    check_row(c.find(key), key);
                }
            }
            ++checked;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    eventually([&] { return checked.load() >= 10; });
    available = E::shrink_below - 1;
    eventually([&] { return capacity() == E::base; });
    stop = true;
    ingress.join();
    assert(live == 2);
    available = E::grow_at;
    eventually([&] { return capacity() > E::base; });
    available = 0;
    eventually([&] { return capacity() == E::base; });
    owner.reset();
    verify(c);
    fail_at = 2;
    available = E::grow_at;
    owner = E::start(c, mu, true, probe);
    eventually([&] { return fail_at == 0; });
    owner.reset();
    assert(c.capacity() == E::base);
    verify(c);
}

// The synthetic base, 4 GiB boundary and 6400 MiB ceiling retain their
// real partial block lengths. History is armed while still at the base.
static void extended() {
    static_assert(E::extended % E::block == 3185 && E::extended > E::limit);
    EgRowCache c;
    c.init(E::base, 144, true);
    assert(c.recent_start17());
    auto append = [&](size_t end) {
        while (c.size() < end) put(c, c.size());
    };
    append(E::base - 17);
    check_row(c.find(c.size()-2), c.size()-2);
    c.recent_batch17(131072);
    c.recent_batch17(1);
    auto selected = c.warm_slots17(1);
    assert(selected.size() == 1 && selected.front() == c.size()-2);
    assert(!E::grow(c, false, E::extended) && !E::grow(c, true, E::extended+1));
    fail_at = 2;
    assert(!E::grow(c, true, E::extended) && !live);
    assert(E::grow(c, true, E::extended) && c.capacity() == E::base+456);
    assert(c.warm_slots17(1) == selected);
    while (c.capacity() < E::extended) {
        append(c.capacity());
        assert(E::grow(c, true, E::extended));
    }
    append(E::extended);
    assert(c.capacity() == E::extended && !E::grow(c, true, E::extended));
    // The guard rejects a new history at this size. Existing history
    // must continue rotating, including hits beyond the old ceiling.
    EgRowCache late;
    late.init(E::extended, 144, true);
    assert(!late.recent_start17());
    for (size_t i = 0; i < 6; ++i) {
        size_t key = E::limit + 1 + i;
        check_row(c.find(key), key);
        c.recent_batch17(131072);
        c.recent_batch17(1);
        auto top = c.warm_slots17(1);
        assert(top.size() == 1 && top.front() == key);
    }
    for (size_t i = 0; i < c.size(); ++i) check_row(c.find(i), i);
    // Merging past bits on trim must not leave references to removed slots.
    assert(!E::trim(c) && c.capacity() == E::extended);
    assert(E::trim(c, E::extended) == E::extended % E::block && !c.find(E::extended-1));
    assert(E::grow(c, true, E::extended));
    append(E::extended);
    c.recent_batch17(131072);
    c.recent_batch17(1);
    put(c, UINT64_MAX);
    check_row(c.find(UINT64_MAX), UINT64_MAX);
    verify(c);
    size_t lost = 0;
    while (c.capacity() > E::base) lost += E::trim(c, E::extended);
    assert(lost == E::extended-E::base && c.capacity() == E::base && live == 2);
    verify(c);
}

static void controller3() {
    EgRowCache c;
    std::mutex mu;
    std::atomic<uint64_t> room{E::grow_at};
    auto probe = [&] { return room.load(); };
    auto capacity = [&] { std::lock_guard<std::mutex> g(mu); return c.capacity(); };
    assert(!setenv("DS4_MI50_EGBURST17", "3", 1));
    c.init(E::base+1, 144, true);
    assert(!E::start(c, mu, true, probe));
    c.init(E::base, 144, true);
    assert(!E::start(c, mu, false, probe));
    for (size_t i = 0; i < E::base-17; ++i) put(c, i);
    auto owner = E::start(c, mu, true, probe);
    assert(owner);
    // Scaled cache fits within the unchanged look-ahead window.
    eventually([&]{ return capacity() == E::extended; });
    room = 0;
    eventually([&]{ return capacity() == E::base; });
    owner.reset();
    assert(c.size() == E::base-17);
    verify(c);
    // Fail the payload allocation for the final block, above the old cap.
    room = E::grow_at;
    fail_at = 10;
    owner = E::start(c, mu, true, probe);
    assert(owner);
    eventually([&]{ return !fail_at && capacity() == E::base; });
    owner.reset();
    assert(c.size() == E::base-17 && live == 2);
    verify(c);
}

int main() {
    startup();
    pressure();
    boundaries();
    controller();
    assert(!live);
    extended();
    assert(!live);
    controller3();
    assert(!live);
}
"""


@unittest.skipUnless(sys.platform == "linux", "Linux anonymous mappings required")
class Burst(unittest.TestCase):
    def test_controller(self):
        compiler = os.environ.get("CXX", "g++")
        if not shutil.which(compiler):
            self.skipTest("C++17 compiler unavailable")
        model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
        ram = model[model.index("uint64_t ram_avail(bool"):model.index("// the device memory the experts")]
        at = model.index("        eg_burst17 = EgBurst17::start(")
        start = model[at:model.index("#endif", at)]
        self.assertLess(model.index("eg_warm17.prepare("), at)
        self.assertLess(model.index("if (!load_experts(err)) return false;"), at)
        self.assertIn("eg_cache.capacity() > (2ull << 30) / 144", model)
        self.assertIn("eg_cache_mu", start)
        self.assertLess(model.index("eg_cache.recent_start17()"), at)
        self.assertLess(model.index("eg_burst17.reset();", model.index("~Impl()")), model.index("eg_warm17.store("))
        source = (SRC / "ds4_egburst17.hpp").read_text(encoding="utf-8")
        # Preserve the production tail lengths, cut only whole blocks and
        # intercept mmap/munmap in the private test copy for failure injection.
        for old, new in (("(2ull << 30) / 144", "4096 + 3640"), ("(4ull << 30) / 144", "3*4096 + 3185"),
                         ("(6400ull << 20) / 144", "5*4096 + 3185"),
                         ("::mmap(", "::fake_map("), ("::munmap(", "::fake_release(")):
            self.assertEqual(source.count(old), 1)
            source = source.replace(old, new)
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder)
            (temp / "ds4_egburst17.hpp").write_text(source, encoding="utf-8")
            cache = (SRC / "ds4_engram_io.hpp").read_text(encoding="utf-8")
            guard = "ccap_ > (4ull << 30) / 144"
            self.assertEqual(cache.count(guard), 1)
            (temp / "ds4_engram_io.hpp").write_text(
                cache.replace(guard, "ccap_ > 3*4096 + 3185"), encoding="utf-8")
            flags = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O1", "-pthread", "-I", str(temp),
                     "-I", str(SRC), "-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([compiler, *flags, "-x", "c++", "-", "-o", "test"], cwd=temp, timeout=100,
                           input=CPP.replace("@RAM@", ram).replace("@START@", start), text=True, check=True)
            subprocess.run(["./test"], cwd=temp, timeout=40, check=True)


if __name__ == "__main__":
    unittest.main()
