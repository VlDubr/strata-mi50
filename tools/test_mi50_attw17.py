#!/usr/bin/env python3
"""Replay MI50 split attention dispatch and the scratch partition without a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50'


def harness():
    h = (SRC / 'ds4_kernels.cuh').read_text(encoding='utf-8')
    k = (SRC / 'ds4_kernels.cu').read_text(encoding='utf-8')
    a = (SRC / 'ds4_attw17.inc').read_text(encoding='utf-8')
    return (HEAD + h[h.index('struct AttnScratch {'):h.index('void sparse_attn(')]
            + a[a.index('namespace mi50_attw17 {'):a.index('__global__ void')]
            + MOCK + k[k.index('static void mi50_decode_attn_launch('):
                       k.index('\n}', k.index('static void mi50_decode_attn_launch(')) + 2] + CHECK)


HEAD = r"""
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <cstring>
constexpr int kWin = 16;
struct dim3 { int x,y,z; dim3(int a,int b=1,int c=1):x(a),y(b),z(c){} };
using cudaStream_t = int;
"""

MOCK = r"""
constexpr int dots = 1, norm = 2, values = 3;
}
namespace mi50_att13 { template<int G, int B> constexpr int attention = 10*G+B; }
static int calls, count;
alignas(256) static uint16_t store[3 * 512 * 512];
static float* aux;
template<class... A> void strata_ds4_launch(int kernel, dim3 grid, int threads, int shared, int s, A... args) {
    assert(!shared && s == 7 && grid.x == 64);
    if (kernel > 3) {
        assert(!calls && threads == 256 && grid.y == count && grid.z == 1);
        assert(kernel == (count == 1 ? 162 : 81));
        calls = 4;
        return;
    }
    assert(kernel == ++calls);
    if (kernel == 1) assert(grid.y == 20 && grid.z == count && threads == 128);
    if (kernel == 2) assert(grid.y == count && grid.z == 1 && threads == 320);
    if (kernel == 3) assert(grid.y == count && grid.z == 2 && threads == 128);
    auto match=[](auto x) {
        if constexpr (std::is_same_v<decltype(x),float*>) return x == aux;
        return false;
    };
    assert((match(args) || ...));
}
"""

CHECK = r"""
int main(int argc, char** argv) {
    assert(argc == 2);
    const int mode = std::atoi(argv[1]);
    for (count = 1; count <= 2; ++count) {
        AttnRows a{};
        AttnScratch scr{store, count + 1, 512};
        for (int i = 0; i < count; ++i) {
            a.nsel[i] = 512;
            a.nwin[i] = 128;
            a.win0[i] = i;
        }
        aux = reinterpret_cast<float*>(store + count * 512 * 512);
        assert(reinterpret_cast<uintptr_t>(aux) + count * 64 * 656 * sizeof(float) <=
               reinterpret_cast<uintptr_t>(store + scr.max_t * 512 * 512));
        auto check = [&](bool ok) {
            calls = 0;
            mi50_decode_attn_launch(nullptr, store, 129, &scr, a, nullptr, count, 1.f, nullptr, 7);
            assert(calls == (ok && (mode == 1 || (mode == 2 && count == 1)) ? 3 : 4));
        };
        check(true);
        --scr.max_t; check(false); ++scr.max_t;
        ++scr.cap; check(false); --scr.cap;
        ++scr.rows; check(false); --scr.rows;
        a.gen = 1; check(false); a.gen = 0;
        assert(!mi50_attw17::ready(a, count, nullptr));
        assert(!mi50_attw17::ready(a, 0, &scr));
        assert(!mi50_attw17::ready(a, 3, &scr));
        for (int t = 0; t < count; ++t) {
            for (int j = 0; j < 512; ++j) { a.nsel[t] = j; check(false); }
            a.nsel[t] = 512;
            for (int j = 1; j < 128; ++j) { a.nwin[t] = j; check(false); }
            a.nwin[t] = 128;
        }
        check(true);
    }
}
"""


class Window(unittest.TestCase):
    def test_strict_window_and_workspace(self):
        cxx = os.environ.get('CXX', 'c++')
        if not shutil.which(cxx):
            self.skipTest('C++ compiler unavailable')
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / 'dispatch'
            flags = ['-fsanitize=undefined', '-fno-sanitize-recover=all'] if os.getenv('UBSAN') else []
            subprocess.run([cxx, '-std=c++17', '-O2', *flags, '-x', 'c++', '-', '-o', str(exe)],
                           input=harness(), text=True, check=True)
            for value in (None, '', '0', '1', '2', '3', '1 ', '01', 'true'):
                env = os.environ.copy()
                env.pop('DS4_MI50_ATW17', None)
                if value is not None:
                    env['DS4_MI50_ATW17'] = value
                subprocess.run([str(exe), value if value in ('1', '2') else '0'], check=True, env=env)


if __name__ == '__main__':
    unittest.main()
