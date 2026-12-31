#!/usr/bin/env python3
"""Check the MI50 expert ring's production release and wait logic on a CPU.

The simulated copy stream knows only what a recorded compute event proves.
Every overwrite must be ordered after the slot's last compute use, even when
the pump stops inside a batch or a resumed prompt starts partway around the ring.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get('CXX', 'c++')
SOURCE = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50/ds4_model.cu'


def harness():
    src = SOURCE.read_text(encoding='utf-8')

    def between(first, after, offset=0):
        start = src.index(first, offset)
        return src[start:src.index(after, start)]

    init = src.index('c.reuse_enabled = !active_prompt_gate')
    return (TEST.replace('@CURSOR@', between('struct FlowCursor {', '\n    };') + '\n};')
            .replace('@INIT@', between('#if defined(STRATA_EXPERIMENTAL_GFX906)',
                                       'if (c.reuse_enabled && (first', init))
            .replace('@PUMP@', between('while (c.n_dma < c.n_read &&', '\n'))
            .replace('@WAIT@', between('const size_t r = c.n_dma % R;', 'const Layer& l ='))
            .replace('@RING@', between('const size_t R = (size_t) c.ring_n, bmax =', '\n'))
            .replace('@RANGE@', between('const size_t i0 = c.n_comp, i1 =', '\n'))
            .replace('@RELEASE@', between('if (c.free_head.empty()) {', 'kick(s);')))


TEST = r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
#include <string>
#include <vector>
#define CK(expr) do { expr; } while (0)

struct Chunk {
    bool direct = false, reuse_enabled = false, lm = false;
    int ring_n, spec_k = -1, n_spec = 0;
    size_t base = 0, n_read = 0, n_dma = 0, n_comp = 0;
    uint64_t it_spec = 0, it_spec_unused = 0;
    std::vector<uint8_t> free_head;
    std::vector<int> ring_free;
    int cs = 0;
};
@CURSOR@

struct Trial {
    Chunk c;
    std::minstd_rand random{101};
    int setting = 1;
    int env_tri(const std::string& key) { assert(key == "DS4_PROMPT_FENCES"); return setting; }

    void run(FlowCursor& cursor, bool grouped, int prompt_seq, int layers) {
        struct { int prompt_seq; } run{prompt_seq};
        // A run starts after draining both streams. No fence from a
        // cancelled run may satisfy an ordering check in the new run.
        cursor.start(c);
        @INIT@
        assert(grouped == !c.free_head.empty());
        @RING@
        c.ring_free.assign(R, 0);
        std::vector<int> last_use(R);
        int s = 0, records = 0, waits = 0, expected_waits = 0;
        c.cs = 0;
        const auto cudaEventRecord = [&](int& event, int stream) {
            assert(stream == s);
            event = stream;
            ++records;
        };
        const auto cudaStreamWaitEvent = [&](int& stream, int event, int) {
            assert(event <= s);
            stream = std::max(stream, event);
            ++waits;
        };
        const auto pump = [&](size_t ready) {
            c.n_read = std::max(c.n_read, ready);
            @PUMP@
                const int before = c.cs;
                @WAIT@
                if (grouped ? last_use[r] > before : c.n_dma >= R)
                    ++expected_waits;
                assert(c.cs >= last_use[r]);
                ++c.n_dma;
            }
        };
        for (int layer = 0; layer < layers; ++layer) {
            const size_t le = c.n_comp + 1 + random() % (3*R);
            while (c.n_comp < le) {
                @RANGE@
                const int n = (int)(i1 - i0);
                assert(i1 > i0 && i1 <= le && i0/R == (i1-1)/R);
                // A read can stall between any two copies. Also allow
                // speculative DMA into the next layer before it routes.
                pump(i0 + random() % (n+1));
                pump(i1 + random() % (2*R));
                assert(c.n_dma >= i1);
                ++s;
                for (size_t i = i0; i < i1; ++i) last_use[i%R] = s;
                @RELEASE@
                c.n_comp = i1;
            }
        }
        assert(records == (grouped ? s : (int)(c.n_comp - c.base)));
        assert(waits == expected_waits);
        cursor.save(c);  // discard issued but unused DMA at yield
    }

    void exercise(int slots) {
        c.ring_n = slots;
#if defined(STRATA_EXPERIMENTAL_GFX906)
        constexpr bool enabled = true;
#else
        constexpr bool enabled = false;
#endif
        for (int phase = 0; phase < slots; ++phase) {
            FlowCursor cursor;
            cursor.phase = phase;
            run(cursor, enabled, 0, 17);
            run(cursor, enabled, 2, 9);
            setting = 0;
            run(cursor, false, 1, 3);
            setting = 1;
            for (auto guard : {&c.direct, &c.reuse_enabled, &c.lm}) {
                run(cursor, enabled, 1, 2);
                *guard = true;
                run(cursor, false, 1, 2);
                *guard = false;
            }
            run(cursor, enabled, 2, 1);
            cursor = {};  // cancel, then reuse the same ring for a serial feed
            run(cursor, false, -1, 8);
        }
    }
};

int main() {
    Trial trial;
    for (int n : {1, 2, 3, 4, 7, 8, 12, 16, 24, 31, 32, 63, 128}) trial.exercise(n);
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class PromptFenceTest(unittest.TestCase):
    def test_ring_overwrite_order(self):
        flags = ['-std=c++17', '-O1']
        if os.environ.get('UBSAN') == '1':
            flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
        with tempfile.TemporaryDirectory(prefix='strata-fences-') as tmp:
            binary = Path(tmp) / 'fences'
            for enabled in (False, True):
                with self.subTest(gfx906=enabled):
                    define = ['-DSTRATA_EXPERIMENTAL_GFX906'] if enabled else []
                    subprocess.run([CXX, *flags, *define, '-x', 'c++', '-', '-o', str(binary)],
                                   input=harness(), text=True, check=True)
                    subprocess.run([str(binary)], cwd=tmp, timeout=10, check=True)


if __name__ == '__main__':
    unittest.main()
