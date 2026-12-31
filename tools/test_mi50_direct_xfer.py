#!/usr/bin/env python3
"""Check MI50 multi-step KV transfers with the engine's Xfer and a CPU stream."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get('CXX', 'c++')
SRC = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50'


def harness():
    model = (SRC / 'ds4_model.cu').read_text(encoding='utf-8')
    header = (SRC / 'ds4_kernels.cuh').read_text(encoding='utf-8')
    first = model.index('bool multi_put(')
    last = model.index('\n    }', model.index('bool multi_get(', first))
    desc = header.index('struct Xfer {')
    return (TEST.replace('@METHODS@', model[first:last] + '\n    }')
            .replace('@XFER@', header[desc:header.index('\n};', desc)] + '\n};'))


TEST = r'''
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#define CK(expr) do { expr; } while (0)
using cudaStream_t = int;
constexpr int kWin = 16, slots = 4, cap = 33, groups = 40, cudaMemcpyDeviceToDevice = 7;
constexpr size_t ckv_rb() { return 64; }
constexpr size_t ik_rb() { return 32; }
constexpr size_t x_cap() { return cap; }
@XFER@
struct WinPlan {
    bool par = true;
    int nrow = 0, pipe_slot = 0, rseq[kWin] = {};
    int64_t rpos[kWin] = {};
    unsigned win = 0;
};
struct Layer {
    int src = 1, ik_src = 1, dev = 1, ratio = 1;
    bool kv_src = true, owns_k = true;
};
struct Dev {
    cudaStream_t st = 0;
    unsigned counter = 0;
    unsigned* xcnt = &counter;
    bool direct_multi = false;
    alignas(16) uint8_t mstage[kWin * (ckv_rb() + ik_rb())];
};
struct SeqState {
    uint8_t *ckv[2][3] = {}, *ik[2][3] = {};
};
using Stage = std::array<uint8_t, cap * (ckv_rb() + ik_rb())>;
struct Src {
    int ratio = 1;
    bool remote = true;
    uint8_t *ckv[3] = {}, *ik[3] = {};
    alignas(16) Stage storage[slots];
    unsigned x_ack[slots * 3 * 32] = {}, x_prev[slots] = {}, ready[slots] = {};
    std::vector<int> readers{0, 2};
    uint8_t* stage(int slot) { return storage[slot].data(); }
    unsigned* flag(int slot) { return &ready[slot]; }
};
struct Trial {
    std::array<Dev, 3> devs;
    Src srcs[2];
    SeqState sqs[kWin];
    using Cache = std::array<uint8_t, groups * (ckv_rb() + ik_rb())>;
    alignas(16) Cache pages[3][kWin];
    int waits = 0, puts = 0, gets = 0, copies = 0;
    int slot = 0, reader = -1;
    unsigned generation = 0;
    std::string err;

    @METHODS@

    void wait_flags(const unsigned* p, int n, int stride, unsigned seq, cudaStream_t s) {
        assert(s == 1 && n == 1 && stride == 32 && !puts);
        auto& sr = srcs[1];
        assert(waits < 2 && p == sr.x_ack + (slot * 3 + sr.readers[waits]) * stride);
        assert(seq && seq == sr.x_prev[slot] && *p >= seq);
        ++waits;
    }
    void cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, cudaStream_t s) {
        assert(kind == cudaMemcpyDeviceToDevice);
        assert(reader < 0 ? s == 1 && !puts : s == reader && gets == 1);
        std::memcpy(dst, src, bytes);
        ++copies;
    }
    // Copy backwards to check that no segment relies on a previous segment.
    static void transfer(const Xfer& x) {
        assert(0 < x.n && x.n <= 4);
        for (int i = x.n - 1; i >= 0; --i) {
            assert((uintptr_t(x.src[i]) | uintptr_t(x.dst[i]) | x.bytes[i]) % 16 == 0);
            assert(x.bytes[i]);
            for (int j = 0; j < i; ++j) {
                const auto a = uintptr_t(x.dst[i]), b = uintptr_t(x.dst[j]);
                assert(a + x.bytes[i] <= b || b + x.bytes[j] <= a);
            }
            std::memcpy(x.dst[i], x.src[i], x.bytes[i]);
        }
    }
    void xfer_put(const Xfer& x, unsigned* p, unsigned seq, unsigned* cnt, cudaStream_t s) {
        assert(!puts && s == 1 && cnt == devs[1].xcnt && seq == generation);
        assert(p == srcs[1].flag(slot) && waits == (srcs[1].x_prev[slot] ? 2 : 0));
        transfer(x);
        *p = seq;
        ++puts;
    }
    void xfer_get(const Xfer& x, const unsigned* p, unsigned seq, cudaStream_t s) {
        assert(!gets && s == reader && p == srcs[1].flag(slot) && seq == generation && *p == seq);
        transfer(x);
        ++gets;
    }

    void inactive() {
        Layer l;
        WinPlan wp;
        wp.nrow = 1;
        Dev& d = devs[1];
        d.direct_multi = true;
        assert(multi_put(l, 1, d, wp, err));
        wp.par = false;
        assert(multi_put(l, 0, d, wp, err));
        wp.par = true;
        l.kv_src = false;
        assert(multi_put(l, 0, d, wp, err));
        l.kv_src = true;
        srcs[1].remote = false;
        assert(multi_put(l, 0, d, wp, err));
        srcs[1].remote = true;
        assert(!puts && !waits && !copies);
    }

    void run(int ratio, bool runs, bool publish_ik, bool direct, int nrow, int phase) {
        const int mask = publish_ik ? 3 : 1;
        Layer l;
        auto& sr = srcs[1];
        l.ratio = sr.ratio = ratio;
        sr.ik[1] = publish_ik ? pages[1][0].data() : nullptr;
        WinPlan wp;
        wp.win = ++generation;
        wp.pipe_slot = slot = (generation - 1 + phase) % slots;
        wp.nrow = nrow;
        for (int t = 0; t < nrow; ++t) {
            wp.rseq[t] = runs ? 3 : (7 * t + 5) % kWin;
            wp.rpos[t] = runs ? 12 + t : (t + 1) * ratio + (t + phase) % ratio;
        }
        for (int di = 0; di < 3; ++di) {
            devs[di].st = di;
            for (int q = 0; q < kWin; ++q) {
                auto* kv = pages[di][q].data();
                sqs[q].ckv[1][di] = kv;
                sqs[q].ik[1][di] = kv + groups * ckv_rb();
                if (di == 1)
                    for (size_t j = 0; j < pages[di][q].size(); ++j)
                        kv[j] = uint8_t((q * 53 + j * 7 + j / 64 + generation) % 251);
                else pages[di][q].fill(0xff);
            }
        }
        // Independent expected bytes, including untouched slots, gaps and inactive groups.
        auto stages = std::array<Stage, slots>{};
        for (int i = 0; i < slots; ++i) stages[i] = sr.storage[i];
        const unsigned prev = sr.x_prev[slot];
        int completed = 0;
        for (int t = 0; t < nrow; ++t) {
            if (wp.rpos[t] % ratio != ratio - 1) continue;
            const auto& page = pages[1][wp.rseq[t]];
            const size_t group = wp.rpos[t] / ratio;
            std::memcpy(stages[slot].data() + completed * ckv_rb(),
                        page.data() + group * ckv_rb(), ckv_rb());
            if (publish_ik)
                std::memcpy(stages[slot].data() + cap * ckv_rb() + completed * ik_rb(),
                            page.data() + groups * ckv_rb() + group * ik_rb(), ik_rb());
            ++completed;
        }
        waits = copies = puts = 0;
        reader = -1;
        devs[1].direct_multi = direct;
        assert(multi_put(l, 0, devs[1], wp, err));
        assert(puts == (completed != 0) && waits == (prev && completed ? 2 : 0));
        assert(sr.x_prev[slot] == (completed ? generation : prev));
        const int sent = completed * (1 + publish_ik);
        assert(copies == (direct && sent <= 4 ? 0 : sent));
        for (int i = 0; i < slots; ++i) assert(stages[i] == sr.storage[i]);
        for (int di : sr.readers) {
            reader = di;
            // Producers and readers can independently fall back, including an IK-only reader.
            devs[di].direct_multi = di == 0 ? !direct : direct;
            const int take = (phase + di) & mask;
            sr.ckv[di] = (take & 1) ? pages[di][0].data() : nullptr;
            sr.ik[di] = (take & 2) ? pages[di][0].data() : nullptr;
            copies = gets = 0;
            assert(multi_get(1, di, wp, err));
            const int received = completed * ((take & 1) + (take >> 1));
            assert(gets == (received != 0));
            assert(copies == (devs[di].direct_multi && received <= 4 ? 0 : received));
            for (int q = 0; q < kWin; ++q) {
                Cache expected;
                expected.fill(0xff);
                for (int t = 0; t < nrow; ++t) {
                    if (wp.rseq[t] != q || wp.rpos[t] % ratio != ratio - 1) continue;
                    const size_t group = wp.rpos[t] / ratio;
                    for (int kind = 1; kind <= 2; ++kind) {
                        if (!(take & kind)) continue;
                        const size_t len = kind == 1 ? ckv_rb() : ik_rb();
                        const size_t at = group * len + (kind == 1 ? 0 : groups * ckv_rb());
                        std::memcpy(expected.data() + at, pages[1][q].data() + at, len);
                    }
                }
                assert(pages[di][q] == expected);
            }
            // run_dev sets this on the same stream after multi_get, even with no completed row.
            sr.x_ack[(slot * 3 + di) * 32] = generation;
        }
    }
};

int main() {
    Trial test{};
    test.inactive();
    for (int n : {1, 2, 3, 4, 5, 8, 16, 0})
        for (int ratio : {1, 2, 4, 8})
            for (int phase = 0; phase < 8; ++phase)
                for (bool runs : {false, true})
                    for (bool ik : {false, true})
                        for (bool direct : {false, true})
                            test.run(ratio, runs, ik, direct, n, phase);
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class DirectXferTest(unittest.TestCase):
    def test_completed_rows_and_reused_slots(self):
        flags = ['-std=c++17', '-O2']
        if os.environ.get('UBSAN') == '1':
            flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
        with tempfile.TemporaryDirectory(prefix='strata-xfer-') as tmp:
            binary = Path(tmp) / 'xfer'
            subprocess.run([CXX, *flags, '-x', 'c++', '-', '-o', str(binary)],
                           input=harness(), text=True, check=True)
            subprocess.run([str(binary)], cwd=tmp, timeout=15, check=True)


if __name__ == '__main__':
    unittest.main()
