"""Run the decode IQ callbacks with the engine's pool and synthetic rows."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"
CXX = os.environ.get("CXX", "c++")

CPP = r"""
#include "ds4_iq_pipeline.hpp"
#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>

using namespace strata::ds4;
constexpr int E = 5120, FF = 2304, kWin = 16, kEntMax = 8, RB = 64;
struct Ent { int e, n, slot0; };
struct Format { int tg, td = 11, d_act = 15; };
namespace gg {
void iq_cpu_gate_up(Format, int g, int u, const void* const* a, int n, float** h,
                    int lo, int hi, float) {
    assert(u == g + 1);
    if (lo == 0 && g % 3 == 0) std::this_thread::yield();
    for (int i = 0; i < n; ++i)
        for (int k = lo; k < hi; ++k)
            h[i][k] = (float) (g + *(const int*) a[i] + k);
}
void iq_cpu_quant(int, const float* h, int n, uint8_t* out) {
    for (int i = 0; i < n; ++i) assert(h[i] == h[0] + i);
    std::memcpy(out, h, sizeof(float) * n);
}
void iq_cpu_down(Format, int d, const void* const* h, int n, float** y, int lo, int hi) {
    for (int i = 0; i < n; ++i)
        for (int k = lo; k < hi; ++k) {
            float v;
            std::memcpy(&v, (const uint8_t*) h[i] + (k % FF) * sizeof(float), sizeof(float));
            y[i][k] = v + d;
        }
}
}

int main(int argc, char** argv) {
    assert(argc == 3);
    const bool enabled = std::atoi(argv[1]);
    Pool pool(std::atoi(argv[2]) - 1);
    Pool* pools[] = {&pool};
    constexpr int NH = 1, FFh = FF, Eh = E, DB = E / RB, l = 0;
    constexpr float lim = 10;
    auto spread = [](int j, int) { return j; };
    auto mx_part_ptr = [](int, int e, int r, int) { return 3 * e + r; };
    auto x_act = [](const Ent& en, int i) { static int a[8] = {0,1,2,3,4,5,6,7}; return &a[i]; };
    auto now_ms = [] { return 0.; };
    std::mt19937 rng(1214);
    for (int test = 0; test < 72; ++test) {
        const int ne = test % 18;
        const int gate_rows = (test / 2) % 3 == 0 ? 32 : (test / 2) % 3 == 1 ? 48 : 64;
        const int GB = FF / gate_rows;
        Format fm{test % 7 == 0 ? 18 : (test % 2 ? 16 : 17)};
        const bool prof_on = test % 13 == 4, cpulog = test % 11 == 3;
        std::vector<Ent> ents;
        std::vector<int> order(ne);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        const int* ord = (test / 3) % 2 ? order.data() : nullptr;
        int slots = 0;
        for (int i = 0; i < ne; ++i) {
            // Mix groups on both sides of the IQ2_XS six-token cutoff.
            const int n = 1 + (int) (rng() % kEntMax);
            ents.push_back({i, n, slots});
            slots += n;
        }
        std::vector<float> c_xhd(slots * FF, -999.f), c_yd(slots * E, -999.f);
        std::vector<uint8_t> data((kWin + slots) * E * 4, 0xab);
        auto* aq = data.data();
        int calls = 0;
        auto run_nodes = [&](int n, const std::function<void(int)>* f) {
            ++calls;
            pool.run(n, f[0]);
        };
        auto run = [&] {
            double tq1 = 0, t_r1 = 0, t_q2 = 0;
            const int lane_rows = 0;
            @ENGINE@
        };
        run();
        const bool expect = enabled && ne >= 2 && ne <= 16 && !prof_on && !cpulog && fm.tg != 18 &&
                            (unsigned) pool.size() <= std::thread::hardware_concurrency();
        assert(calls == (expect ? 0 : 2));
        for (auto en : ents)
            for (int i = 0; i < en.n; ++i)
                for (int k = 0; k < E; ++k)
                    assert(c_yd[(en.slot0 + i) * E + k] == 6 * en.e + 2 + i + k % FF);
        for (int i = 0; i < kWin * E * 4; ++i) assert(aq[i] == 0xab);
    }
}
"""


class Pipeline(unittest.TestCase):
    @unittest.skipUnless(shutil.which(CXX), "requires C++17")
    def test_pool(self):
        model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
        start = model.index("auto gate_band =", model.index("void cpu_experts_iq("))
        end = model.index("if (cpulog) t_r2", start)
        flags = ["-std=c++17", "-O2", "-I", str(SRC), "-pthread"]
        if os.getenv("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory() as d:
            cpp = Path(d) / "pipeline.cpp"
            exe = Path(d) / "pipeline"
            cpp.write_text(CPP.replace("@ENGINE@", model[start:end]), encoding="utf-8")
            subprocess.run([CXX, *flags, str(cpp), "-o", str(exe)], check=True)
            for batch in ("0", "1"):
                for option in ("0", "1"):
                    for threads in ("1", "8"):
                        env = dict(os.environ, DS4_POOL_BATCH_DONE=batch, DS4_IQ_PIPELINE=option)
                        subprocess.run([str(exe), option, threads], env=env, timeout=30, check=True)


if __name__ == "__main__":
    unittest.main()
