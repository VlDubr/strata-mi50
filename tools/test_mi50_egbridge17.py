#!/usr/bin/env python3
"""Exercise the actual Engram bridge and compact CLOCK on Linux without GPUs or model files.

CXX=g++ UBSAN=1 python3 tools/test_mi50_egbridge17.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_egbridge17.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def harness():
    # Keep Pack's real fields, mapping, destructor and tensor lookup, without the GPU model loader.
    model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
    fields = model[model.index("struct Tensor {"):model.index("    bool load(const std::string& d,", model.index("struct Pack {"))]
    lookup = model[model.index("    const Tensor* get(const std::string& n)"):model.index("    bool direct_reads =")]
    return '#include "ds4_egbridge17.hpp"\nnamespace strata::ds4 {\n' + fields + lookup + "};\n}\n" + CPP


CPP = r"""
#include <cassert>
#include <limits>
#include <sys/wait.h>

using namespace strata::ds4;
using Keys = std::vector<uint64_t>;
constexpr uint64_t ram = 2ull << 30;
constexpr uint64_t cap = ram / 144;
constexpr auto dir = EgWarmStart17::dir;
const std::string image = std::string(dir) + "/rows.bin";
const std::vector<int> layers = {1, 14};
const std::string first = "layers.1.engram.embed.weight", second = "layers.14.engram.embed.weight";

static void add(EgRowCache& c, uint64_t key) {
    auto* data = c.put(key);
    assert(data);
    for (unsigned j = 0; j < 144; ++j) data[j] = uint8_t(key * 13 + j * 7 + (key >> 32));
}
static Keys selected(EgRowCache& c, size_t limit = SIZE_MAX) {
    Keys out;
    for (auto slot : c.warm_slots17(limit)) {
        uint64_t k = UINT64_MAX;
        const uint8_t* data = nullptr;
        assert(c.warm_row17(slot, k, data) && data);
        for (unsigned j = 0; j < 144; ++j) assert(data[j] == uint8_t(k * 13 + j * 7 + (k >> 32)));
        out.push_back(k);
    }
    return out;
}
static void clock_checks() {
    EgRowCache c;
    uint64_t key = 0;
    const uint8_t* row = nullptr;
    assert(selected(c).empty() && !c.warm_row17(0, key, row));
    c.init(3, 144, false);
    add(c, 0);
    assert(selected(c).empty() && !c.warm_row17(0, key, row));
    c.init(1, 144, true);
    add(c, 0);
    assert(selected(c, 0).empty() && selected(c, 1) == Keys{0});
    assert(c.find(0));
    add(c, 1);
    assert(selected(c) == Keys{1} && !c.find(0));
    assert(!c.warm_row17(1, key, row) && !c.warm_row17(UINT32_MAX, key, row));

    c.init(5, 144, true);
    for (auto k : {0, 1, 8, 9}) add(c, k);
    assert(selected(c, 2) == Keys({8, 9}));
    assert(c.find(0) && c.find(8));
    assert(selected(c, 1) == Keys{8});
    assert(selected(c, 2) == Keys({0, 8}));
    assert(selected(c, 3) == Keys({9, 0, 8}));
    assert(selected(c, 4) == Keys({0, 1, 8, 9}));
    add(c, 16);
    add(c, 17);  // CLOCK skips referenced slot 0, reuses slot 1, advances to slot 2.
    assert(selected(c) == Keys({8, 9, 16, 0, 17}));
    assert(selected(c, 2) == Keys({17, 8}));
    assert(selected(c, 3) == Keys({0, 17, 8}));
    add(c, 24);
    assert(!c.find(9) && selected(c) == Keys({16, 0, 17, 8, 24}));
    for (auto k : selected(c)) assert(c.find(k));
    add(c, 25);  // All referenced, one whole revolution, then evict the oldest.
    assert(selected(c) == Keys({0, 17, 8, 24, 25}));

    c.init(4097, 144, true);
    for (size_t i = 0; i < c.capacity(); ++i) add(c, i * 8);
    assert(c.find(63 * 8) && c.find(64 * 8) && c.find(4096 * 8));
    assert(selected(c, 3) == Keys({63 * 8, 64 * 8, 4096 * 8}));
    assert(selected(c, ds4_egwarm17::kMaxRows).size() == 4097);
}

struct Fixture {
    Pack pk;
    std::vector<std::string> paths;
    explicit Fixture(const std::string& file) : paths({"ignored", file}) {
        pk.gguf = true;
        pk.eg_layers = 2;
        pk.fds = {-1, open(file.c_str(), O_RDONLY | O_CLOEXEC)};
        assert(pk.fds[1] >= 0);
        pk.t[first] = {"IQ4_NL", 1, 192, 4*144, {4,256}};
        pk.t[second] = {"IQ4_NL", 1, 192+4*144, 3*144, {3,256}};
    }
    void reject(size_t capacity = 4, unsigned bytes = 144, bool compact = true, uint64_t available = ram) {
        EgRowCache c;
        c.init(capacity, bytes, compact);
        EgWarmStart17 b;
        const auto before = paths;
        b.prepare(pk, layers, paths, c, available);
        assert(!b.armed && !c.size() && before == paths);
    }
};
static void validation(const std::string& file) {
    Fixture f(file);
    f.reject(0);
    f.reject(cap + 1);
    f.reject(3, 143);
    f.reject(3, 144, false);
    f.reject(3, 144, true, ram - 1);
    f.reject(3, 144, true, UINT64_MAX);
    f.pk.gguf = false;
    f.reject();
    f.pk.gguf = true;
    f.pk.eg_layers = 1;
    f.reject();
    f.pk.eg_layers = 2;
    auto& t = f.pk.t[second];
    const auto good = t;
    t.dtype = "Q6_K"; f.reject(); t = good;
    t.shape = {3,128}; f.reject(); t = good;
    t.shape = {3}; f.reject(); t = good;
    t.shape = {0,256}; f.reject(); t = good;
    t.shape = {4,256}; f.reject(); t = good;
    --t.bytes; f.reject(); t = good;
    t.off = 192; f.reject(); t = good;
    t.off = UINT64_MAX; f.reject(); t = good;
    t.file = 0; f.reject(); t = good;
    t.file = 2; f.reject(); t = good;
    f.pk.t.erase(second);
    f.reject();
    f.pk.t[second] = good;
    f.paths.pop_back();
    f.reject();
}
static void restart(const std::string& file) {
    const Keys expected{0, 1, 8, 17, 24};  // last row of each tensor included
    Fixture f(file);
    EgWarmStart17 b;
    EgRowCache c;
    c.init(cap, 144, true);  // exact 2 GiB limit, allocate only touched blocks
    b.prepare(f.pk, layers, f.paths, c, ram);
    assert(b.armed && !c.size() && f.paths[0] == "ignored");
    assert(f.paths[1] == "/proc/self/fd/" + std::to_string(f.pk.fds[1]));
    {
        EgRowCache wrong;
        wrong.init(1, 1, true);
        *wrong.put(0) = 7;
        b.store(wrong, ram);
        assert(access(image.c_str(), F_OK) != 0);
        wrong.init(1, 144, false);
        add(wrong, 0);
        b.store(wrong, ram);
        assert(access(image.c_str(), F_OK) != 0);
        // Reusing an armed bridge for a rejected pack must invalidate its previous source.
        auto reused = b;
        f.pk.gguf = false;
        reused.prepare(f.pk, layers, f.paths, c, ram);
        assert(!reused.armed);
        f.pk.gguf = true;
        wrong.init(1, 144, true);
        add(wrong, 0);
        reused.store(wrong, ram);
        assert(access(image.c_str(), F_OK) != 0);
    }
    for (auto k : expected) add(c, k);
    b.store(c, ram - 1);
    b.store(c, UINT64_MAX);
    assert(access(image.c_str(), F_OK) != 0);
    b.store(c, ram);
    assert(access(image.c_str(), F_OK) == 0);
    {
        EgWarmStart17 small;
        EgRowCache tmp;
        tmp.init(expected.size() - 1, 144, true);
        small.prepare(f.pk, layers, f.paths, tmp, ram);
        assert(small.armed && !tmp.size() && !access(image.c_str(), F_OK));
    }
    const auto child = fork();
    assert(child >= 0);
    if (!child) {
        Fixture reopened(file);
        EgWarmStart17 again;
        EgRowCache imported;
        imported.init(expected.size(), 144, true);
        again.prepare(reopened.pk, layers, reopened.paths, imported, ram);
        assert(again.armed && selected(imported) == expected && access(image.c_str(), F_OK) != 0);
        // No cache misses, no puts and no new traffic after import.
        again.store(imported, ram);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    EgWarmStart17 final;
    EgRowCache loaded;
    loaded.init(expected.size(), 144, true);
    final.prepare(f.pk, layers, f.paths, loaded, ram);
    assert(selected(loaded) == expected && access(image.c_str(), F_OK) != 0);
    assert(loaded.find(0));
    add(loaded, 16);
    assert(selected(loaded) == Keys({8, 17, 24, 0, 16}));

    // A late digest failure must discard every staged row and keep the
    // image. The engine can still populate the original cache from GGUF.
    b.store(c, ram);
    {
        int fd2 = open(image.c_str(), O_RDWR);
        uint8_t byte = 0;
        assert(fd2 >= 0 && lseek(fd2, -1, SEEK_END) >= 0 && read(fd2, &byte, 1) == 1);
        byte ^= 1;
        assert(lseek(fd2, -1, SEEK_END) >= 0 && write(fd2, &byte, 1) == 1 && !close(fd2));
        EgWarmStart17 bad;
        EgRowCache tmp;
        tmp.init(expected.size(), 144, true);
        bad.prepare(f.pk, layers, f.paths, tmp, ram);
        assert(bad.armed && !tmp.size() && !access(image.c_str(), F_OK));
        for (auto k : expected) assert(!tmp.find(k));
        add(tmp, 0);
        assert(selected(tmp) == Keys{0});
        assert(ds4_egwarm17::clear(dir));
    }

    // Duplicate in a digest-valid image must discard the entire staging cache.
    assert(ds4_egwarm17::save(dir, b.source, 3, [&](uint64_t i, uint64_t& k, const uint8_t*& p) {
        return c.warm_row17(i == 2 ? 0 : uint32_t(i), k, p);
    }));
    EgRowCache empty;
    empty.init(5, 144, true);
    EgWarmStart17 dup;
    dup.prepare(f.pk, layers, f.paths, empty, ram);
    assert(dup.armed && !empty.size() && !empty.find(0) && !empty.find(1));
    assert(ds4_egwarm17::clear(dir));

    // The fd alias must keep reading the originally opened inode across pathname replacement.
    const std::string replacement = file + ".new";
    int fd = open(replacement.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    assert(fd >= 0 && !ftruncate(fd, 192+7*144) && !close(fd));
    assert(!rename(replacement.c_str(), file.c_str()));
    fd = open(f.paths[1].c_str(), O_RDONLY);
    uint8_t marker = 0;
    assert(fd >= 0 && pread(fd, &marker, 1, 192) == 1 && marker == 73);
    close(fd);
    b.store(c, ram);  // unlink changed ctime, old source cannot be published
    assert(access(image.c_str(), F_OK) != 0);
}
int main(int argc, char** argv) {
    assert(argc == 2);
    int fd = open(argv[1], O_CREAT | O_EXCL | O_RDWR, 0600);
    assert(fd >= 0 && !ftruncate(fd, 192+7*144) && pwrite(fd, "I", 1, 192) == 1 && !close(fd));
    clock_checks();
    validation(argv[1]);
    {
        Fixture f(argv[1]);
        EgWarmStart17 bridge;
        EgRowCache cache;
        cache.init(6, 144, true);
        bridge.prepare(f.pk, layers, f.paths, cache, ram);
        assert(bridge.armed && cache.recent_start17());
        for (auto k : Keys{0, 1, 8, 17, 24}) add(cache, k);
        cache.recent_batch17(131072);
        assert(cache.find(24));
        cache.recent_batch17(131072);
        assert(cache.find(0) && cache.find(1));
        auto slots = cache.warm_slots17(2);
        assert((selected(cache, 2) == Keys{0, 1}));
        assert(ds4_egwarm17::save(dir, bridge.source, slots.size(),
                                  [&](uint64_t i, uint64_t& k, const uint8_t*& p) {
            return cache.warm_row17(slots.at(i), k, p);
        }));
        Fixture reopened(argv[1]);
        EgWarmStart17 next;
        EgRowCache imported;
        imported.init(6, 144, true);
        next.prepare(reopened.pk, layers, reopened.paths, imported, ram);
        assert(next.armed && (selected(imported) == Keys{0, 1}) && access(image.c_str(), F_OK) != 0);
    }
    restart(argv[1]);
}
"""


@unittest.skipUnless(sys.platform == "linux", "requires Linux tmpfs")
class Bridge(unittest.TestCase):
    def test_restart_and_clock(self):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            self.skipTest("C++17 compiler unavailable")
        with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory(dir="/dev/shm") as memory:
            root = Path(out)
            # Only the test copies see a temporary directory on WSL's swappable /dev/shm.
            for name, old, new in (("ds4_egbridge17.hpp", "/run/strata-egwarm", memory),
                                   ("ds4_egwarm17.hpp", "!noswap(dir.fd)", "false")):
                src = (SRC / name).read_text(encoding="utf-8")
                self.assertEqual(src.count(old), 1)
                (root / name).write_text(src.replace(old, new), encoding="utf-8")
            (root / "test.cpp").write_text(harness(), encoding="utf-8")
            flags = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2", "-pthread", "-I", str(SRC),
                     "-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([cxx, *flags, "test.cpp", "-o", "test"], cwd=root, check=True, timeout=90)
            subprocess.run(["./test", str(root / "synthetic")], cwd=root, check=True, timeout=45)


if __name__ == "__main__":
    unittest.main()
