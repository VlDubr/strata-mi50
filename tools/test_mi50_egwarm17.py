#!/usr/bin/env python3
"""CPU-only Linux restart-cache checks. Run with CXX=g++ or CXX=clang++, optionally UBSAN=1."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HEADER = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50/ds4_egwarm17.hpp"

CPP = r"""
#include "cache.hpp"
#include <cassert>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/wait.h>

using namespace ds4_egwarm17;
using namespace ds4_egwarm17::detail;

static int budget = -1;
extern "C" ssize_t __real_write(int, const void*, size_t);
extern "C" ssize_t __wrap_write(int fd, const void* p, size_t n) {
    if (budget < 0) return __real_write(fd, p, n);
    if (!budget) { errno = ENOSPC; return -1; }
    n = std::min(n, size_t(budget));
    budget -= int(n);
    return __real_write(fd, p, n);
}

static constexpr uint64_t count = 517;
static bool get(uint64_t i, uint64_t& key, const uint8_t*& row) {
    static uint8_t data[144];
    for (unsigned j = 0; j < sizeof(data); ++j) data[j] = uint8_t(i * 19 + j);
    key = 8 * (i / 2) + (i % 2);
    row = data;
    return true;
}
static void roundtrip(const char* dir, const Source& s, uint64_t n) {
    uint64_t calls = 0;
    assert(load(dir, s, n, [&](uint64_t key, const uint8_t* bytes) {
        uint64_t expected;
        const uint8_t* row;
        get(calls++, expected, row);
        return key == expected && !std::memcmp(bytes, row, 144);
    }));
    assert(calls == n);
}
int main(int argc, char** argv) {
    assert(argc == 4);
    const char* dir = argv[1];
    const std::string file = std::string(dir) + "/rows.bin", temp = std::string(dir) + "/.rows.tmp";
    Fd shard(open(argv[2], O_CREAT | O_EXCL | O_RDWR, 0600));
    assert(shard.fd >= 0);
    constexpr uint64_t width = 300 * 144;
    assert(!ftruncate(shard.fd, 192 + 2 * width));
    Source s{shard.fd, {192, 192 + width}, {width, width}};
    assert(!save(dir, s, 1, get));
    assert(capture(s));
    assert(has_noswap("34 1 4:3 / /mnt/a\\040b rw - tmpfs tmpfs rw,size=512k,noswap\n", 34));
    assert(!has_noswap("34 1 4:3 / /mnt/noswap rw - tmpfs none rw,noswapx\n", 34));
    assert(!has_noswap("34 1 4:3 / /mnt rw - tmpfs none rw,noswap\n", 3));
    assert(!has_noswap("34 1 4:3 / /mnt rw - ext4 none rw,noswap\n", 34));
#ifdef POLICY
    Fd d(open(dir, O_RDONLY | O_DIRECTORY));
    assert(d.fd >= 0);
    if (!noswap(d.fd)) {
        assert(!save(dir, s, count, get));
        assert(access(file.c_str(), F_OK) < 0);
    } else {
        assert(save(dir, s, count, get));
        roundtrip(dir, s, count);
        assert(clear(dir));
    }
    return 0;
#endif
    const auto miss = [&] {
        unsigned calls = 0;
        assert(!load(dir, s, count, [&](uint64_t, const uint8_t*) { ++calls; return true; }));
        assert(calls == 0);
    };
    miss();
    assert(!save(nullptr, s, 1, get) && !save(".", s, 1, get));
    struct statfs scratch{};
    assert(!statfs(argv[3], &scratch));
    if (scratch.f_type != TMPFS_MAGIC) assert(!save(argv[3], s, 1, get));
    assert(!save(dir, s, 0, get) && !save(dir, s, kMaxRows + 1, get));
    assert(!save(dir, s, 601, get));
    for (int i = 0; i < 2; ++i) {
        auto bad = s;
        bad.bytes[i] = 0;
        assert(!capture(bad));
        bad = s;
        ++bad.bytes[i];
        assert(!capture(bad));
        bad = s;
        bad.offset[i] = UINT64_MAX;
        assert(!capture(bad));
        bad = s;
        bad.offset[i] = bad.offset[1-i];
        assert(!capture(bad));
    }
    {
        Fd stale(open(temp.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600));
        assert(stale.fd >= 0);
    }
    assert(save(dir, s, count, get));
    roundtrip(dir, s, count);
    {
        Fd d(directory(dir));
        assert(d.fd >= 0 && !save(dir, s, count, get) && !clear(dir));
        miss();
    }
    assert(!load(dir, s, count-1, discard));
    assert(!load(dir, s, count, [](uint64_t, const uint8_t*) { return false; }));
    assert(!load(dir, s, count, [](uint64_t, const uint8_t*) -> bool { throw 1; }));
    // A staged consumer retains the image on failure. The directory lock
    // excludes other publishers throughout the callback and consumption.
    const auto consume = LoadMode::ConsumeStaged;
    assert(!load(dir, s, count, [](uint64_t, const uint8_t*) { return false; }, consume));
    roundtrip(dir, s, count);
    assert(!load(dir, s, count, [](uint64_t, const uint8_t*) -> bool { throw 1; }, consume));
    roundtrip(dir, s, count);
    {
        Fd stale(open(temp.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600));
        assert(stale.fd >= 0);
    }
    uint64_t received = 0;
    assert(load(dir, s, count, [&](uint64_t, const uint8_t*) {
        if (++received == count) {
            assert(!clear(dir) && !save(dir, s, 1, get));
            assert(access(file.c_str(), F_OK) == 0);
        }
        return true;
    }, consume));
    assert(received == count && access(file.c_str(), F_OK) && access(temp.c_str(), F_OK));
    assert(save(dir, s, count, get));
    // Replace the name without changing the open inode's data. Do not remove
    // the replacement. Cooperating publishers normally cannot race this way.
    const auto moved = std::string(dir) + "/moved";
    received = 0;
    assert(load(dir, s, count, [&](uint64_t, const uint8_t*) {
        if (++received == count) {
            assert(!rename(file.c_str(), moved.c_str()));
            Fd next(open(file.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600));
            assert(next.fd >= 0);
        }
        return true;
    }, consume));
    struct stat retained{};
    assert(!stat(file.c_str(), &retained) && !retained.st_size);
    assert(!rename(moved.c_str(), file.c_str()));
    roundtrip(dir, s, count);
    const auto child = fork();
    assert(child >= 0);
    if (!child) {
        Fd again(open(argv[2], O_RDONLY));
        auto other = s;
        other.fd = again.fd;
        assert(capture(other));
        roundtrip(dir, other, count);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    Source other = s;
    std::swap(other.offset[0], other.offset[1]);
    assert(capture(other) && !load(dir, other, count, discard));
    other = s;
    other.bytes[0] -= 144;
    assert(capture(other) && !load(dir, other, count, discard));
    Fd another(open((std::string(dir)+"/other").c_str(), O_CREAT | O_EXCL | O_RDWR, 0600));
    assert(!ftruncate(another.fd, 192 + 2 * width));
    other = s;
    other.fd = another.fd;
    assert(capture(other) && !load(dir, other, count, discard));

    for (uint64_t bad : {uint64_t(2), uint64_t(8 * 300 + 1), UINT64_MAX}) {
        assert(!save(dir, s, 1, [&](uint64_t i, uint64_t& k, const uint8_t*& p) {
            get(i, k, p); k = bad; return true;
        }));
    }
    for (auto limit : {0, 130, 50000, int(length(count) - 1)}) {
        budget = limit;
        assert(!save(dir, s, count, get));
        budget = -1;
        assert(access(temp.c_str(), F_OK) < 0);
        roundtrip(dir, s, count);
    }
    assert(!save(dir, s, 1, [](uint64_t, uint64_t&, const uint8_t*&) -> bool { throw 1; }));
    assert(!save(dir, s, 1, [](uint64_t, uint64_t&, const uint8_t*&) { return true; }));
    assert(!save(dir, s, 1, [&](uint64_t i, uint64_t& k, const uint8_t*& p) {
        Fd t(open(temp.c_str(), O_WRONLY));
        assert(pwrite(t.fd, "!", 1, 0) == 1);
        return get(i,k,p);
    }));
    roundtrip(dir, s, count);
    assert(!symlink(file.c_str(), temp.c_str()));
    assert(!save(dir, s, 1, get));
    assert(!unlink(temp.c_str()));
    roundtrip(dir, s, count);

    assert(!chmod(dir, 0755));
    assert(!save(dir, s, 1, get));
    miss();
    assert(!chmod(dir, 0700));
    assert(!chmod(file.c_str(), 0644));
    miss();
    assert(!save(dir, s, 1, get) && !clear(dir));
    assert(!chmod(file.c_str(), 0600));
    assert(!link(file.c_str(), temp.c_str()));
    miss();
    assert(!unlink(temp.c_str()));
    assert(!symlink(dir, temp.c_str()));
    assert(!load(temp.c_str(), s, count, discard));
    assert(!mkdir((std::string(dir) + "/sub").c_str(), 0700));
    assert(!save((temp + "/sub").c_str(), s, 1, get));
    assert(!unlink(temp.c_str()));

    for (off_t pos : {0L, 8L, 24L, 56L, 120L, 128L, off_t(length(count)-1)}) {
        Fd f(open(file.c_str(), O_RDWR));
        uint8_t b;
        assert(pread(f.fd, &b, 1, pos) == 1);
        b ^= 1;
        assert(pwrite(f.fd, &b, 1, pos) == 1);
        miss();
        assert(save(dir, s, count, get));
    }
    // Even an internally consistent digest cannot make an out-of-range key valid.
    {
        Fd f(open(file.c_str(), O_RDWR));
        std::vector<uint8_t> bytes(length(count)-sizeof(Digest));
        assert(transfer(f.fd, bytes.data(), bytes.size(), false));
        uint64_t bad = 8 * 300;
        std::memcpy(bytes.data()+sizeof(Header), &bad, sizeof(bad));
        Digest d;
        Hash hash;
        assert(hash.add(bytes.data(), bytes.size()) && hash.finish(d));
        assert(!lseek(f.fd, 0, SEEK_SET) && transfer(f.fd, bytes.data(), bytes.size(), true) &&
               transfer(f.fd, &d, sizeof(d), true));
        miss();
        assert(save(dir, s, count, get));
    }
    assert(!truncate(file.c_str(), length(count)+1));
    miss();
    assert(!truncate(file.c_str(), length(count)-1));
    miss();
    assert(save(dir, s, 1, get));
    roundtrip(dir, s, 1);
    assert(!unlink(file.c_str()) && !symlink(argv[2], file.c_str()));
    miss();
    assert(!clear(dir) && !save(dir, s, 1, get));
    assert(!unlink(file.c_str()) && !mkfifo(file.c_str(), 0600));
    miss();
    assert(!unlink(file.c_str()));
    assert(save(dir, s, count, get));
    assert(!ftruncate(shard.fd, 193 + 2 * width));
    assert(!save(dir, s, count, get));
    miss();
    assert(capture(s));
    miss();
    assert(save(dir, s, count, get));
    usleep(1000);
    assert(pwrite(shard.fd, "x", 1, 192) == 1);
    assert(!save(dir, s, count, get));
    assert(capture(s));
    miss();
    assert(clear(dir) && clear(dir));
    assert(save(dir, s, count, get));
    assert(!rename(file.c_str(), (std::string(dir) + "/verified").c_str()));
}
"""


@unittest.skipUnless(sys.platform == "linux", "requires Linux tmpfs")
class WarmRows(unittest.TestCase):
    def exercise(self, policy):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            self.skipTest("C++17 compiler unavailable")
        with tempfile.TemporaryDirectory(dir="/var/tmp") as out, tempfile.TemporaryDirectory(dir="/dev/shm") as memory:
            root = Path(out)
            src = HEADER.read_text(encoding="utf-8")
            flags = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2", "-Wl,--wrap=write"]
            if policy:
                flags += ["-DPOLICY"]
            else:
                # WSL /dev/shm can be swappable. Relax only this predicate in the isolated
                # test copy for synthetic rows. The shipping header has no bypass.
                self.assertEqual(src.count("!noswap(dir.fd)"), 1)
                src = src.replace("!noswap(dir.fd)", "false")
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            (root / "cache.hpp").write_text(src, encoding="utf-8")
            (root / "test.cpp").write_text(CPP, encoding="utf-8")
            subprocess.run([cxx, *flags, "test.cpp", "-o", "test"], cwd=root, check=True, timeout=90)
            subprocess.run(["./test", memory, str(root / "shard"), out], cwd=root, check=True, timeout=45)
            if not policy:
                blob = (Path(memory) / "verified").read_bytes()
                self.assertEqual(hashlib.sha256(blob[:-32]).digest(), blob[-32:])

    def test_mount_policy(self):
        self.exercise(True)

    def test_rows_and_faults(self):
        self.exercise(False)


if __name__ == "__main__":
    unittest.main()
