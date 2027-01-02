#!/usr/bin/env python3
"""Check both sides of the MI50 expert ring's production fences on a CPU.

The simulated copy stream knows only what a recorded compute event proves.
Every overwrite must be ordered after the slot's last compute use, even when
the pump stops inside a batch or a resumed prompt starts partway around the ring.
Likewise compute must see every DMA and a resident restore must see its last use.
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

    shadow = src.index('bool init_prompt_shadow(')
    # Use the complete device check, including the inner Linux-only eviction policy.
    flow = '#if defined(STRATA_USE_HIP)\n        if (env_tri("DS4_MI50_FLOW15")'
    return (TEST.replace('@CURSOR@', between('struct FlowCursor {', '\n    };') + '\n};')
            .replace('@FLAG@', between('bool resident_batch =', '\n'))
            .replace('@STATS@', between('bool flow15 =', 'cudaEvent_t bounds_ready'))
            .replace('@DEVICE@', between(flow, '\n        }\n#endif', shadow) + '\n        }\n#endif')
            .replace('@INIT@', between('c.reuse_enabled = !active_prompt_gate',
                                       'if (c.reuse_enabled && (first'))
            .replace('@PUMP@', between('while (c.n_dma < c.n_read &&', 'if (it.bad.load'))
            .replace('@WAIT@', between('const size_t r = c.n_dma % R;', 'const Layer& l ='))
            .replace('@FILL@', between('const size_t next = c.n_dma + 1;', 'c.stream_bytes +='))
            .replace('@RING@', between('const size_t R = (size_t) c.ring_n, bmax =', 'int v_done'))
            .replace('@RANGE@', between('const size_t i0 = c.n_comp, i1 =', '\n'))
            .replace('@READY@', between('if (!last_item.resident_batch)', 'const uint8_t* base = c.ring'))
            .replace('@RELEASE@', between('if (c.free_head.empty()) {', 'kick(s);'))
            .replace('@RESTORE@', between('if (c.prompt_direct && le > lb)', 'for (int j = 0;')))


TEST = r'''
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <vector>
#define CK(expr) do { expr; } while (0)

struct Clock { size_t compute = 0, dma = 0; };

struct Chunk {
    struct Item {
        std::atomic<int> left{0};
        @FLAG@
        bool reuse_from = false;
        int stage = -1, resident = -1;
    };
    std::deque<Item> items;
    bool direct = false, reuse_enabled = false, lm = false, prompt_direct = true, evict17 = false;
    int ring_n, spec_k = -1, n_spec = 0;
    size_t base = 0, n_read = 0, n_dma = 0, n_comp = 0, spec_begin = 0;
    uint64_t it_spec = 0, it_spec_unused = 0;
    std::vector<uint8_t> free_head;
    @STATS@
    std::vector<Clock> ring_free, ring_fill, stage_ev;
    Clock cs;
};
@CURSOR@

struct Trial {
    Chunk c;
    std::minstd_rand random{101};
    size_t bypassed = 0;
    int setting = 1;
    int env_tri(const std::string& key) {
        assert(key == "DS4_PROMPT_FENCES" || key == "DS4_MI50_FLOW15" || key == "DS4_MI50_FLOW15_CHECK");
        return setting;
    }
    static Chunk::Item& fit(Chunk& c, size_t i) { return c.items.at(i - c.base); }

    void enable(const char* arch, int slots = 48) {
        struct cudaDeviceProp { const char* gcnArchName; };
        struct { int id; } devs[] = {{0}};
        constexpr int cudaSuccess = 0;
        auto cudaGetDeviceProperties = [&](cudaDeviceProp* p, int) { p->gcnArchName = arch; return cudaSuccess; };
        std::vector<Chunk*> chunks{&c};
        c.flow15 = c.evict17 = false;
        @DEVICE@
    }

    void run(FlowCursor& cursor, bool grouped, int prompt_seq, int layers,
             bool active_prompt_gate = false, bool replay = false) {
        struct { int prompt_seq, yoco, reuse_chunks; std::vector<int64_t> p0; } run{prompt_seq, -1, 0, {131072}};
        const bool qstate = prompt_seq >= 0;
        const int nk = c.reuse_enabled ? 4 : 1;
        // A run starts after draining both streams. No fence from a
        // cancelled run may satisfy an ordering check in the new run.
        cursor.start(c);
        const bool first = true;
        @INIT@
        assert(grouped == !c.free_head.empty());
        if (active_prompt_gate) assert(!c.reuse_enabled);
        const size_t R = c.ring_n;
        c.items.clear();
        c.ring_free.assign(R, {});
        c.ring_fill.assign(R, {});
        c.stage_ev.assign(R, {});
        std::vector<size_t> last_use(R), resident_ready(R), last_read(R);
        size_t releases = 0, waits = 0, fills = 0, expected_waits = 0, fill_waits = 0;
        Clock s;
        c.cs = {0, c.base};
        const auto cudaEventRecord = [&](Clock& event, const Clock& stream) {
            event = stream;
            if (&stream == &s) ++releases;
        };
        const auto cudaStreamWaitEvent = [&](Clock& stream, Clock event, int) {
            assert(event.compute <= s.compute && event.dma <= c.cs.dma);
            stream.compute = std::max(stream.compute, event.compute);
            stream.dma = std::max(stream.dma, event.dma);
            if (&stream == &c.cs) ++waits;
            else ++fill_waits;
        };
        size_t end = c.base + (replay ? 0 : random() % (2*R));
        size_t routed_begin = c.base;
        c.spec_begin = c.base;
        // Model out-of-order reader completions. A later item may be
        // ready first but only the contiguous prefix can reach the DMA loop.
        const auto pump = [&](size_t ready) {
            while (c.n_read < end) {
                auto& item = c.items.emplace_back();
                if (replay) {
                    // Four chunks on one layer. Admit eight experts, hit all,
                    // replace one hit by a regular ring item, then hit all.
                    const size_t slot = c.n_read % R;
                    if ((c.n_read / R) % 4 != 2 || slot != 1) item.resident = (int)slot;
                } else if (random() % 3 == 0) {
                    item.stage = c.n_read % R;
                    item.left = 1 + random() % 3;
                } else if (c.reuse_enabled && c.n_read < c.spec_begin && random() % 2) {
                    item.resident = random() % R;
                }
                ++c.n_read;
            }
            for (size_t i = c.n_dma; i < std::min(end, c.n_comp + R); ++i) {
                auto& left = fit(c, i).left;
                if (i < ready) left = 0;
                else if (left && random() % 2) --left;
            }
            @PUMP@
                const size_t before = c.cs.compute;
                @WAIT@
                if (grouped ? last_use[r] > before : c.n_dma >= R)
                    ++expected_waits;
                assert(c.cs.compute >= last_use[r]);
                ++c.cs.dma;
                if (it.resident >= 0 && resident_ready[it.resident] > routed_begin)
                    it.resident = -1;  // no hit on a new admission within this chunk
                if (it.resident >= 0 && resident_ready[it.resident]) it.reuse_from = true;
                else if (it.resident >= 0) {
                    // First use fills an empty resident. Later hits read it
                    // directly without transferring any bytes on this stream.
                    assert(c.cs.compute >= last_read[it.resident]);
                    resident_ready[it.resident] = c.cs.dma;
                }
                @FILL@
                if (c.ring_fill[r].dma == c.cs.dma) ++fills;
                if (it.stage >= 0) assert(c.stage_ev[r].dma == c.cs.dma);
                ++c.n_dma;
            }
        };
        pump(c.base + random() % (R+1));
        for (int layer = 0; layer < layers; ++layer) {
            @RING@
            const size_t lb = c.n_comp;
            routed_begin = lb;
            assert(c.spec_begin == lb);
            // Routing can extend the speculative prefix already in flight.
            const size_t le = end + (replay ? R : (layer % 3 ? random() % (3*R) : 0));
            end = le;
            if (layer + 1 < layers || prompt_seq >= 0) {
                c.spec_begin = le;
                if (!replay) end += random() % (2*R);
            }
            while (c.n_comp < le) {
                @RANGE@
                const int n = (int)(i1 - i0);
                assert(i1 > i0 && i1 <= le && i0/R == (i1-1)/R);
                // A read can stall between any two copies. Also allow
                // speculative DMA into the next layer before it routes.
                pump(i0 + random() % (n+1));
                pump(i1 + random() % (2*R));
                assert(c.n_dma >= i1);
                bool resident = grouped && c.flow15 && c.reuse_enabled && c.prompt_direct;
                for (size_t i = i0; i < i1; ++i) resident &= fit(c, i).reuse_from;
                const auto& last_item = fit(c, i1 - 1);
                assert(last_item.resident_batch == resident);
                const size_t before = fill_waits;
                @READY@
                assert(fill_waits == before + !resident);
                if (resident) {
                    ++bypassed;
                    assert(c.ring_fill[(i1 - 1) % R].dma < i1);
                } else assert(s.dma == i1);
                ++s.compute;
                for (size_t i = i0; i < i1; ++i) {
                    last_use[i%R] = s.compute;
                    const int j = fit(c, i).resident;
                    if (j < 0) continue;
                    assert(resident_ready[j] && s.dma >= resident_ready[j]);
                    last_read[j] = s.compute;
                }
                @RELEASE@
                c.n_comp = i1;
                pump(i1 + random() % (R+1));
            }
            if (c.reuse_enabled && (layer % 4 == 3 || layer + 1 == layers)) {
                const size_t before = waits;
                @RESTORE@
                assert(waits == before + (le > lb));
                if (le > lb) {
                    assert(c.cs.compute == s.compute);
                    for (size_t read : last_read) assert(c.cs.compute >= read);
                    std::fill(resident_ready.begin(), resident_ready.end(), 0);
                }
                waits = before;  // the profile counts only overwrite waits
            }
        }
        assert(releases == (grouped ? s.compute : c.n_comp - c.base));
        // A restore can already cover the following ring wait.
        if (!c.reuse_enabled) assert(waits == expected_waits);
        if (grouped && c.flow15) assert(fills >= fill_waits);
        else assert(fills == c.n_dma - c.base);
        if (grouped && c.flow15 && R >= 8 && layers >= 10) {
            assert(releases < (c.n_comp - c.base) / 2);
            assert(fills < (c.n_dma - c.base) / 2);
            assert(waits < (c.n_dma - R) / 2);
        }
        if (c.trace_fences) {
            assert(c.fences.releases == releases && c.fences.fills == fills && c.fences.waits == waits);
            assert(c.fences.issued == c.n_dma - c.base && c.fences.consumed == c.n_comp - c.base);
            assert(c.fences.wrapped == (c.n_dma > R ? c.n_dma - R : 0));
            assert(c.fences.fill_waits == fill_waits && c.fences.active_batches == s.compute);
        }
        cursor.save(c);  // discard issued but unused DMA at yield
    }

    void exercise(int slots) {
        c.ring_n = slots;
#if defined(STRATA_EXPERIMENTAL_GFX906)
        constexpr bool enabled = true;
#else
        constexpr bool enabled = false;
#endif
        enable("gfx9060");
        assert(!c.flow15 && !c.evict17);
        enable("gfx906", 40);
        assert(!c.evict17);
        c.prompt_direct = false;
        enable("gfx906");
        assert(!c.flow15);
        c.prompt_direct = true;
        setting = 0;
        enable("gfx906");
        assert(!c.flow15);
        setting = 1;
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
            enable("gfx906:sramecc-:xnack-");
            assert(c.flow15 == enabled);
#if defined(__linux__)
            assert(c.evict17 == enabled);
#endif
            c.reuse_enabled = true;
            run(cursor, enabled, 3, 29);
            run(cursor, enabled, -1, 12);
            c.direct = true;
            run(cursor, false, 1, 3);
            c.direct = false;
            setting = 0;
            run(cursor, false, 1, 3);
            setting = 1;
            run(cursor, enabled, 3, 11, true);
            c.flow15 = false;
        }
        if (slots == 8) {
            FlowCursor cursor;
            enable("gfx906");
            c.reuse_enabled = true;
            const size_t before = bypassed;
            run(cursor, enabled, 0, 8, false, true);
            // Repeat after restoring all original residents in chunk four.
            assert(bypassed == before + (enabled ? 10 : 0));
            c.flow15 = c.reuse_enabled = false;
        }
    }
};

int main() {
    Trial trial;
    for (int n : {1, 2, 3, 4, 7, 8, 12, 16, 24, 31, 32, 63, 128}) trial.exercise(n);
#if defined(STRATA_EXPERIMENTAL_GFX906)
    assert(trial.bypassed > 0);
#else
    assert(trial.bypassed == 0);
#endif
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
                    define = ['-DSTRATA_EXPERIMENTAL_GFX906', '-DSTRATA_USE_HIP'] if enabled else []
                    subprocess.run([CXX, *flags, *define, '-x', 'c++', '-', '-o', str(binary)],
                                   input=harness(), text=True, check=True)
                    subprocess.run([str(binary)], cwd=tmp, timeout=30, check=True,
                                   env={**os.environ, 'DS4_FLOW_STATS': '1', 'DS4_MI50_EVICT17': '1'})


if __name__ == '__main__':
    unittest.main()
