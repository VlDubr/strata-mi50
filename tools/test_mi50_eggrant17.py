#!/usr/bin/env python3
"""Offline EGBURST17=2 checks. Reuse the V1 mmap fault injector."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_mi50_egburst17 as v1

CPP = (v1.CPP[:v1.CPP.index("static std::unordered_map")] +
       v1.CPP[v1.CPP.index("static uint8_t expected"):v1.CPP.index("static void fill")] +
       v1.CPP[v1.CPP.index("template<class Predicate>"):v1.CPP.index("static void controller")] +
       r"""
static_assert(E::reserve_rows == 294912 && E::grow_at == 16*GiB && E::shrink_below == 14*GiB);
static void append(EgRowCache& c, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        size_t key = c.size();
        put(c, key);
        assert(c.size() == key+1);
    }
}
static void sample(EgRowCache& c) {
    for (size_t i = 0; i < c.size(); i += 127) check_row(c.find(i), i);
    check_row(c.find(c.size()-1), c.size()-1);
    assert(!c.find(c.size()));
}
static void lazy() {
    EgRowCache c;
    c.init(E::base, 144, true);
    append(c, E::base-E::reserve_rows);
    assert(!E::grow(c,true) && !live);
    append(c, 1);
    assert(!E::grow(c)); // V1 still requires a full cache.
    for (int fail : {1,2}) {
        fail_at=fail;
        assert(!E::grow(c,true) && !live && c.capacity()==E::base);
    }
    assert(E::grow(c,true) && live==2 && c.capacity()==E::base);
    assert(!E::trim(c));
    fail_at=2;
    assert(!E::grow(c,true) && live==2);
    // Ingress overtakes the worker. Lazy put must consume preallocated
    // storage and then build the last short block on its own.
    append(c, E::base-c.size()-17);
    assert(c.recent_start17());
    sample(c);
    c.recent_batch17(131072);
    c.recent_batch17(1);
    const auto recent=c.warm_slots17(256);
    fail_at=2;
    assert(!E::grow(c,true) && c.capacity()==E::base);
    assert(E::grow(c,true) && c.capacity()==E::base+456);
    assert(c.warm_slots17(256)==recent);
    sample(c);
    assert(E::grow(c,true));
    fail_at=1;
    assert(!E::grow(c,true));
    assert(!E::trim(c) && !E::trim(c) && c.capacity()==E::base);
    sample(c);
    assert(E::grow(c,true));
    append(c,473);
    sample(c);
    assert(E::trim(c)==456);
    sample(c);
}
static void bursts() {
    EgRowCache c;
    c.init(E::base,144,true);
    append(c,E::base-E::reserve_rows+1);
    unsigned turns=0;
    while (E::grow(c,true)) assert(++turns<=73);
    assert(turns==72 && c.capacity()==E::base+456);
    // Materialized base tail was unpublished before this step. Retire
    // with an empty upper range, then grow again before filling the tail.
    assert(E::trim(c)==0 && c.capacity()==E::base);
    assert(E::grow(c,true));
    for (int batch=0;batch<2;++batch) {
        append(c,147456);
        turns=0;
        while (E::grow(c,true)) assert(++turns<=36);
        assert(turns==36 && c.capacity()-c.size()>=E::reserve_rows);
    }
    sample(c);
    while (c.capacity()<E::limit) {
        append(c,4096);
        assert(E::grow(c,true));
    }
    assert(!E::grow(c,true));
    append(c,E::limit-c.size());
    assert(!E::grow(c,true));
    sample(c);
    size_t lost=0;
    while (c.capacity()>E::base) lost+=E::trim(c);
    assert(lost==E::limit-E::base && c.size()==E::base);
    sample(c);
}
static void controller2() {
    EgRowCache c;
    std::mutex mu;
    std::atomic<uint64_t> room{E::grow_at-1};
    std::atomic<int> probes{0};
    auto probe=[&] {
        std::lock_guard<std::mutex> g(mu);
        ++probes;
        return room.load();
    };
    c.init(E::base,144,true);
    append(c,E::base-8192);
    for (auto v: {"02","2x","03","3x","4"}) {
        assert(!setenv("DS4_MI50_EGBURST17",v,1));
        assert(!E::start(c,mu,true,probe));
    }
    assert(!setenv("DS4_MI50_EGBURST17","2",1));
    assert(!E::start(c,mu,false,probe));
    auto owner=E::start(c,mu,true,probe);
    assert(owner);
    auto capacity=[&] {std::lock_guard<std::mutex> g(mu);return c.capacity();};
    eventually([&]{return probes.load()>=2;});
    assert(capacity()==E::base);
    room=E::grow_at;
    eventually([&]{return capacity()>E::base;});
    {
        std::lock_guard<std::mutex> g(mu);
        assert(c.capacity()<E::base+E::reserve_rows);
        append(c,4096);
    }
    eventually([&]{return capacity()>=E::base-4096+E::reserve_rows;});
    room=0;
    eventually([&]{return capacity()==E::base;});
    owner.reset();
    sample(c);
    // Failure after the first extension must revoke even unused grants.
    room=E::grow_at;
    fail_at=4;
    owner=E::start(c,mu,true,probe);
    eventually([&]{return !fail_at && capacity()==E::base;});
    owner.reset();
    sample(c);
}
int main() {
    lazy(); assert(!live);
    bursts(); assert(!live);
    controller2(); assert(!live);
}
""")


@unittest.skipUnless(sys.platform == "linux", "Linux anonymous mappings required")
class Grant(unittest.TestCase):
    def test_controller(self):
        src = (v1.SRC / "ds4_egburst17.hpp").read_text(encoding="utf-8")
        for old, new in (("(2ull << 30) / 144", "73*4096 + 3640"),
                         ("(4ull << 30) / 144", "180*4096 + 3185"),
                         ("::mmap(", "::fake_map("), ("::munmap(", "::fake_release(")):
            self.assertEqual(src.count(old), 1)
            src = src.replace(old, new)
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "ds4_egburst17.hpp").write_text(src, encoding="utf-8")
            flags = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O1", "-pthread",
                     "-I", folder, "-I", str(v1.SRC), "-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([os.environ.get("CXX","g++"), *flags, "-x", "c++", "-", "-o", "test"],
                           input=CPP, text=True, cwd=folder, check=True, timeout=100)
            subprocess.run(["./test"], cwd=folder, timeout=40, check=True)


if __name__ == "__main__":
    unittest.main()
