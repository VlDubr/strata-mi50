#!/usr/bin/env python3
"""Exercise the actual GGUF -> VRAM load loop with host-only CUDA and file fakes."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get("CXX", "c++")
MODEL = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50/ds4_model.cu"

TEST = r'''
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

constexpr int count = 48;
constexpr int cudaHostAllocPortable = 0, cudaMemcpyHostToDevice = 0, cudaSuccess = 0;
std::atomic<int> copied[count], released[count][3], total;
int fail;
std::atomic<bool> early;

namespace os {
void advise(int fd, uint64_t off, uint64_t len, bool need) {
    const int r = fd - 10;
    assert(!need && r >= 0 && r < 3 && len == uint64_t(r + 7));
    assert(off >= uint64_t(r * 300) && (off - r * 300) % 40 == 0);
    const int e = int((off - r * 300) / 40);
    // Each third expert belongs to the CPU lane. Both members must already
    // have their own slice. Nothing gets dropped after just the first copy.
    assert(e < count && e % 3 && e != fail && copied[e] == 2);
    assert(released[e][r].fetch_add(1) == 0);
    if (total < 2 * count * 2 / 3) early.store(true);
}
}
void cudaHostAlloc(void** p, size_t n, int) { *p = std::malloc(n); }
void cudaFreeHost(void* p) { std::free(p); }
void cudaSetDevice(int) {}
int cudaMemcpy(void* dst, const void* src, size_t bytes, int) {
    int e = *static_cast<const uint8_t*>(src);
    int m = static_cast<const uint8_t*>(src)[1];
    assert(bytes == 2 && dst && m == copied[e]);
    if (e == fail && m == 1) return -1;
    std::memcpy(dst, src, bytes);
    ++copied[e];
    ++total;
    return 0;
}

struct Model {
    struct Layer {
        int il = 0, n_exp = count, nm = 2, dev = 0;
        int mx_file[3] = {0, 1, 2};
        uint64_t mx_off[3] = {0, 300, 600}, mx_stride[3] = {40, 40, 40};
        size_t blob = 4;
        int slot[count] = {};
    };
    struct { bool verbose = false, expert_cache = false; int mmap_experts = 0; std::string ram_stripe; } o;
    struct { int n_exp = count; } g;
    struct { int fds[3] = {10, 11, 12}; } pk;
    struct { int id = 0; } devs[2];
    bool ram_tier = false;
    uint8_t output[2][count][2]{};
    std::array<Layer, 1> L;
    Layer second;
    std::vector<uint32_t> prof = std::vector<uint32_t>(count);
    Model() {
        second.dev = 1;
        for (int i = 0; i < count; ++i) L[0].slot[i] = i % 3 ? i : -1;
    }
    const Layer& member(const Layer& l, int m) { return m ? second : l; }
    size_t mx_part_bytes(const Layer&, int r) { return r + 7; }
    double now_ms() { return 1.; }
    size_t unit(const Layer&) { return 2; }
    bool read_mx(const Layer&, int e, uint8_t* b) { b[0] = uint8_t(e); return true; }
    void blob_to_half(const Layer&, const uint8_t* src, int m, uint8_t* dst) {
        dst[0] = src[0]; dst[1] = uint8_t(m);
    }
    void* sat(const Layer&, const Layer& x, int s, size_t) { return output[x.dev][s]; }
    @LOAD@
        assert(warm.size() == count / 3);
        for (auto& w : warm) assert(w.e % 3 == 0);
        return true;
    }
};
static void run(const char* setting, bool early_mode, int bad = -1, int feature = 0) {
    if (setting) setenv("DS4_MI50_LOAD17", setting, 1); else unsetenv("DS4_MI50_LOAD17");
    Model m;
    if (feature == 1) m.o.expert_cache = true;
    if (feature == 2) m.ram_tier = true;
    if (feature == 3) m.o.mmap_experts = 1;
    if (feature == 4) m.o.ram_stripe = "1";
    for (int i = 0; i < count; ++i) {
        copied[i] = 0;
        for (auto& x : released[i]) x = 0;
    }
    total = 0; fail = bad; early = false;
    std::string err;
    bool ok = m.load_experts_mx(err);
    assert(ok == (bad < 0));
    if (ok) assert(early == early_mode);
    else assert(copied[bad] == 1 && !err.empty());
    for (int i = 0; i < count; ++i) {
        if (ok) assert(copied[i] == (i % 3 ? 2 : 0));
        for (auto& x : released[i]) assert(x == int((ok || early_mode) && copied[i] == 2));
        for (int j = 0; j < copied[i]; ++j) assert(m.output[j][i][0] == i && m.output[j][i][1] == j);
    }
}
int main() {
    run(nullptr, false);
    run("0", false);
    run("1x", false);
    run("0", false, 17);
    for (int i = 1; i <= 4; ++i) run("1", false, -1, i);
#if defined(__linux__) && defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    run("1", true);
    run("1", true, 17);
#else
    run("1", false);
    run("1", false, 17);
#endif
}
'''


@unittest.skipUnless(os.name == "posix" and shutil.which(CXX), "requires POSIX and a C++17 compiler")
class Load17(unittest.TestCase):
    def test_release_order(self):
        cpp = MODEL.read_text(encoding="utf-8")
        start = cpp.index("bool load_experts_mx(std::string& err)")
        stop = cpp.index("std::stable_sort(warm.begin()", start)
        source = TEST.replace("@LOAD@", cpp[start:stop])
        flags = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread", "-O1"]
        if os.environ.get("UBSAN") == "1":
            flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        for macros in ([], ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]):
            with self.subTest(macros=macros), tempfile.TemporaryDirectory() as d:
                exe = str(Path(d) / "probe")
                subprocess.run([CXX, *flags, *macros, "-x", "c++", "-", "-o", exe],
                               input=source, text=True, check=True)
                subprocess.run([exe], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
