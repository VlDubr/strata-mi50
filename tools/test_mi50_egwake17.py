"""Check the real MI50 Engram queue with small and concurrent batches."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"

PROBE = r"""
#include "ds4_engram_io.hpp"
#include <cassert>
#include <array>
using namespace strata::ds4;

constexpr int width = 144;
constexpr int sizes[] = {0, 1, 4, 8, 12, 13, 16, 24, 48, 96, 256, 257, 4096};
struct Batch {
    EgBatch b;
    std::vector<std::array<uint8_t, width + 2>> out;
    void prepare(int n, int turn, size_t length) {
        assert(!b.left.load());
        b.clear();
        out.resize(n);
        b.reads.resize(n);
        for (int i = 0; i < n; ++i) {
            out[i].fill(0xa6);
            EgRead& r = b.reads[i];
            r.file = 0;
            r.off = (i == n/2 && turn % 3 == 0) ? length - 73 : size_t((i*37 + turn) % 4096) * width;
            r.n = width;
            r.dst = out[i].data()+1;
        }
    }
    void verify(const std::vector<uint8_t>& data) {
        assert(!b.left.load() && b.ok.size() == b.reads.size());
        for (size_t i = 0; i < out.size(); ++i) {
            const EgRead& r = b.reads[i];
            assert(out[i].front() == 0xa6 && out[i].back() == 0xa6);
            assert(b.ok[i] == (r.off + width <= data.size()));
            if (b.ok[i]) assert(!std::memcmp(data.data()+r.off, r.dst, width));
        }
    }
};

int main(int argc, char** argv) {
    assert(argc == 2);
    std::vector<uint8_t> data(4096*width);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t((i * 13 + i/width) % 251);
    FILE* f = std::fopen(argv[1], "wb");
    assert(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
    assert(!std::fclose(f));
    unsetenv("DS4_MI50_EGWAKE17");
    assert(!eg_wake_limit17(64));
    for (auto v : {"", "0", "1", "3", "7", "11", "15", "17", "32", "04", " 4", "4 ", "+4", "4x", "true"}) {
        setenv("DS4_MI50_EGWAKE17", v, 1);
        assert(!eg_wake_limit17(64));
    }
    for (int cap : {0, 4, 8, 12, 16}) {
        setenv("DS4_MI50_EGWAKE17", std::to_string(cap).c_str(), 1);
        for (int threads : {16, 31, 32, 64}) {
            const int limit = eg_wake_limit17(threads);
            assert(limit == (threads >= 32 ? cap : 0));
            for (int n : sizes) {
                const int step = eg_read_step17(n, threads, limit);
                if (n && limit && n <= 256) {
                    assert(step == (n + cap - 1) / cap && (n + step - 1) / step <= cap);
                } else {
                    assert(step == std::max(1, std::min(32, n / (threads * 4))));
                }
            }
        }
        EgReader reader;
        reader.start({argv[1]}, cap ? 64 : 16);
        std::vector<std::thread> producers;
        for (int id = 0; id < 6; ++id) producers.emplace_back([&, id] {
            Batch a, b;
            for (int i = 0; i < 24; ++i) {
                const int turn = i + id;
                a.prepare(sizes[turn % std::size(sizes)], turn, data.size());
                b.prepare(sizes[(turn+5) % std::size(sizes)], turn+1, data.size());
                reader.submit(a.b);
                reader.submit(b.b);
                reader.wait(a.b);
                a.verify(data);
                reader.wait(b.b);
                b.verify(data);
            }
        });
        for (auto& t : producers) t.join();
        reader.stop();
    }
}
"""


@unittest.skipUnless(sys.platform.startswith("linux"), "uses POSIX reads")
class EgWake17(unittest.TestCase):
    def test_queue(self):
        compiler = os.environ.get("CXX", "c++")
        if not shutil.which(compiler):
            self.skipTest("C++17 compiler required")
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "probe"
            flags = ["-O1", "-pthread", "-Wall", "-Wextra", "-Werror",
                     "-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"]
            if os.environ.get("UBSAN") == "1":
                flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
            subprocess.run([compiler, "-std=c++17", *flags, "-I", str(SRC), "-x", "c++", "-", "-o", str(exe)],
                           input=PROBE, text=True, check=True, timeout=100)
            subprocess.run([str(exe), str(Path(work) / "rows")], check=True, timeout=60)


if __name__ == "__main__":
    unittest.main()
