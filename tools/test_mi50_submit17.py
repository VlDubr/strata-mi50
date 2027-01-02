#!/usr/bin/env python3
"""Exercise the actual bounds event setup and layer_chunk wait with a fake runtime.

CXX=g++ UBSAN=1 python3 tools/test_mi50_submit17.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_submit17.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODEL = (ROOT / "engine/src/dsv41_mi50/ds4_model.cu").read_text(encoding="utf-8")
CXX = os.environ.get("CXX", "c++")


def section(first, after, scope=""):
    start = MODEL.index(first, MODEL.index(scope))
    return MODEL[start:MODEL.index(after, start)]


def harness():
    # Keep both production pump predicates. The mock can stall their bodies,
    # progress, or fail, without any SDK, disk reads or worker threads.
    pump = "    bool flow_pump(Chunk& c,"
    return (TEST.replace("@FIELDS@", section("    cudaEvent_t bounds_ready", "    uint64_t wire"))
            .replace("@CREATE@", section('                    if (env_tri("DS4_PROMPT_OVERLAP")',
                                         "                    cp->io ="))
            .replace("@WAIT@", section("        static const bool pump_wait =",
                                       "        std::vector<int> b(c.bounds_pin", "    bool layer_chunk(")
                     .replace("std::this_thread::sleep_for(", "fake_sleep("))
            .replace("@READ@", section("while (c.n_read < end)", "{", pump))
            .replace("@DMA@", section("while (c.n_dma < c.n_read", "{", pump)))


TEST = r"""
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#ifdef TEST_OTHER_OS
#undef __linux__
#endif
using std::size_t;
using cudaEvent_t = int*;
constexpr unsigned cudaEventDisableTiming = 2;
#ifdef TEST_SUPPORTED
constexpr unsigned cudaEventBlockingSync = 1;
#endif
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaErrorNotReady = 5;
const char* cudaGetErrorString(int e) {
    assert(e == 8 || e == 9);
    return e == 9 ? "query failure" : "sync failure";
}
struct cudaDeviceProp { int warpSize; const char* gcnArchName; };
struct Chunk {
@FIELDS@
    bool flow = true;
    size_t base = 41, n_read = 41, n_dma = 41, n_comp = 41;
    std::vector<int> items;
    int ring_n = 3;
};
struct Fake {
    int dma_stalls = 0;
    bool overlap = true, fail_create = false, fail_pump = false, stall = false;
    int polls = 0, pending = 3, pumps = 0, query_result = 0, sync_result = 0;
    int events = 0, streams = 0, handle = 7;
    unsigned flags = 0;
    int sleeps = 0, probes = 0;
    int warp = 64;
    const char* arch = "gfx906:sramecc+:xnack-";
    bool fail_props = false;
    struct Device { int id = 6; } devs[1];
    size_t di = 0;
    int cudaGetDeviceProperties(cudaDeviceProp* p, int id) {
        ++probes;
        assert(id == 6);
        *p = {warp, arch};
        return fail_props ? 11 : 0;
    }

    int env_tri(const char* key) {
        assert(!std::strcmp(key, "DS4_PROMPT_OVERLAP"));
        return overlap;
    }
    int cudaEventCreateWithFlags(cudaEvent_t* event, unsigned f) {
        flags = f;
        if (fail_create) return 7;
        *event = &handle;
        return 0;
    }
    int query() {
        assert(polls < 10);
        return ++polls <= pending ? cudaErrorNotReady : query_result;
    }
    int cudaEventQuery(cudaEvent_t event) { assert(event == &handle); return query(); }
    int cudaStreamQuery(int s) { assert(s == 8); return query(); }
    int cudaEventSynchronize(cudaEvent_t event) { assert(event == &handle); ++events; return sync_result; }
    int cudaStreamSynchronize(int s) { assert(s == 8); ++streams; return sync_result; }

#define CK(expr) do { if ((expr) != 0) { err = "runtime"; return false; } } while (0)
    bool setup(Chunk* cp, std::string& err) {
@CREATE@
        return true;
    }
    bool wait(Chunk& c, std::string& err, int T = 768) {
        const int s = 8;
        auto fake_sleep = [&](std::chrono::microseconds delay) {
            const size_t end = c.base + c.items.size();
            assert(delay.count() >= 50 && delay.count() <= 150);
            assert(c.flow && c.bounds_ready && c.bounds_idle17 && T >= c.bounds_idle_rows17);
            assert(c.n_read == end && (c.n_dma == end || c.n_dma >= c.n_comp + (size_t)c.ring_n));
            assert(!events && !streams && polls <= pending);
            ++sleeps;
        };
@WAIT@
        return true;
    }
    bool flow_pump(Chunk& c, std::string& err) {
        assert(!sleeps);  // only an irrevocably drained queue may sleep
        ++pumps;
        const size_t end = c.base + c.items.size(), R = (size_t)c.ring_n;
        @READ@{
            if (stall) break;
            ++c.n_read;
        }
        @DMA@{
            if (stall || pumps <= dma_stalls) break;
            if (fail_pump) { err = "read"; return false; }
            ++c.n_dma;
        }
        return true;
    }
};

int main(int argc, char** argv) {
    assert(argc == 5);
    const int min_rows = std::atoi(argv[4]);
    const bool idle_mode = std::atoi(argv[3]) != 0;
    const bool blocking = std::atoi(argv[1]) != 0;
    const bool enabled = std::atoi(argv[2]) != 0;
    // Exhaust the end-of-list and ring boundaries, with and without a stall.
    for (bool overlap : {true,false}) for (bool flow : {true,false})
    for (bool stall : {true,false}) for (int ring : {1,3,11})
    for (int count = 0; count <= ring + 2; ++count)
    for (int read = 0; read <= count; ++read)
    for (int dma = 0; dma <= read && dma <= ring; ++dma) {
        Fake f;
        Chunk c;
        std::string err;
        f.overlap = overlap;
        f.stall = stall;
        c.flow = flow;
        c.ring_n = ring;
        c.items.resize(count);
        c.n_read += read;
        c.n_dma += dma;
        assert(f.setup(&c,err));
        const bool block = overlap && blocking;
        assert(f.flags == (overlap ? (block ? 3u : 2u) : 0u));
        assert(c.bounds_blocking17 == block);
        assert(c.bounds_idle17 == (idle_mode && overlap));
        assert(c.bounds_idle_rows17 == (idle_mode && overlap ? min_rows : 768));
        assert(f.probes == int(idle_mode && overlap));
        const bool poll = enabled && flow;
        const bool idle = read == count && (dma == count || dma == ring);
        const int expected = !poll ? 0 : !block ? 3 : idle ? 0 : stall ? 3 : 1;
        assert(f.wait(c,err) && err.empty());
        const int asleep = poll && c.bounds_idle17 ? f.pending - expected : 0;
        assert(f.sleeps == asleep && f.pumps == expected && f.polls == (poll ? expected + asleep + 1 : 0));
        assert(f.events == int(overlap) && f.streams == int(!overlap));
        assert(c.n_read == c.base + (poll && !stall ? count : read));
        assert(c.n_dma == c.base + (poll && !stall ? (count < ring ? count : ring) : dma));
    }
    for (bool overlap : {true,false}) {
        for (int query : {0, 9}) for (int sync : {0, 8}) for (int pending : {0, 2}) {
            Fake f;
            Chunk c;
            std::string err;
            f.overlap = overlap;
            assert(f.setup(&c,err));
            f.pending = pending;
            f.query_result = query;
            f.sync_result = sync;
            const bool lost_query = enabled && overlap && idle_mode && query;
            assert(f.wait(c,err) == !(sync || lost_query));
            if (lost_query) {
                assert(err.find("query failure") != std::string::npos);
                assert((err.find("sync failure") != std::string::npos) == bool(sync));
            } else assert(err == (sync ? "runtime" : ""));
            assert(f.sleeps == (enabled && overlap && idle_mode ? pending : 0));
            assert(f.events == int(overlap) && f.streams == int(!overlap));
            assert(f.pumps == (enabled && !(blocking && overlap) ? pending : 0));
        }
        Fake f;
        Chunk c;
        std::string err;
        f.overlap = overlap;
        assert(f.setup(&c,err));
        f.fail_pump = true;
        c.items.resize(1);
        ++c.n_read;
        assert(f.wait(c,err) == !enabled);
        assert(err == (enabled ? "read" : ""));
        assert(f.pumps == int(enabled) && f.streams + f.events == int(!enabled));
    }
    for (int rows : {1, 2, 64, 511, 512, 681, 683, 745, 767, 768, 3072}) {
        for (bool busy : {false,true}) for (bool stall : {false,true}) {
            Fake f; Chunk c; std::string err;
            assert(f.setup(&c,err));
            if (busy) c.items.resize(1);
            f.stall = stall;
            f.pending = 7;
            assert(f.wait(c,err,rows));
            int work = !enabled ? 0 : !blocking ? 7 : !busy ? 0 : stall ? 7 : 1;
            int sleeps = enabled && idle_mode && rows >= min_rows ? 7 - work : 0;
            assert(f.sleeps == sleeps && f.pumps == work);
            assert(f.polls == (enabled ? 1 + work + sleeps : 0));
            assert(f.events == 1 && !f.streams);
        }
    }
    // The read cursor reaches the end first. A DMA stalled for two
    // calls can still progress and must not trigger sleep or an early sync.
    {
        Fake f; Chunk c; std::string err;
        assert(f.setup(&c,err));
        c.items.resize(4); f.dma_stalls = 2; f.pending = 7;
        assert(f.wait(c,err));
        assert(c.n_read == c.base + (enabled ? 4 : 0));
        assert(c.n_dma == c.base + (enabled ? 3 : 0));
        assert(f.pumps == (!enabled ? 0 : blocking ? 3 : 7));
        assert(f.sleeps == (enabled && idle_mode ? 4 : 0));
        assert(f.events == 1 && !f.streams);
    }
    // Query failures during or after pumping still synchronize.
    for (bool busy : {false,true}) {
        Fake f; Chunk c; std::string err;
        assert(f.setup(&c,err));
        c.items.resize(2); c.n_read += 2; f.stall = busy;
        f.query_result = 9;
        bool observed = enabled && idle_mode;
        assert(f.wait(c,err) == !observed);
        assert(f.events == 1 && !f.streams);
        assert(f.sleeps == (observed && !busy ? 2 : 0));
        assert(f.pumps == (!enabled ? 0 : blocking && !busy ? 1 : 3));
    }
    for (auto arch : {"gfx906", "gfx9060", "gfx900", "gfx906:foo"}) for (int warp : {32,64}) {
        Fake f; Chunk c; std::string err;
        f.arch = arch; f.warp = warp;
        bool supported = warp == 64 && (!std::strcmp(arch,"gfx906") || !std::strcmp(arch,"gfx906:foo"));
        assert(f.setup(&c,err));
        assert(c.bounds_idle17 == (idle_mode && supported));
        assert(c.bounds_idle_rows17 == (idle_mode && supported ? min_rows : 768));
        assert(c.bounds_blocking17 == (blocking && (!idle_mode || supported)));
        assert(f.wait(c,err));
        assert(f.sleeps == (enabled && idle_mode && supported ? 3 : 0));
    }
    {
        Fake f; Chunk c; std::string err;
        f.fail_props = true;
        assert(f.setup(&c,err) == !idle_mode);
        assert(err == (idle_mode ? "runtime" : ""));
    }
    Fake f;
    Chunk c;
    std::string err;
    f.fail_create = true;
    assert(!f.setup(&c,err) && err == "runtime");
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class Submit17Test(unittest.TestCase):
    def test_bounds(self):
        flags = ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        hip = "-DSTRATA_USE_HIP"
        gfx = "-DSTRATA_EXPERIMENTAL_GFX906"
        supported = ["-DTEST_SUPPORTED"] if sys.platform.startswith("linux") else []
        with tempfile.TemporaryDirectory(prefix="strata-submit17-") as tmp:
            binary = Path(tmp) / "probe"
            for defines in [(), (hip,), (gfx,), (hip, gfx, "-DTEST_OTHER_OS"), (hip, gfx, *supported)]:
                with self.subTest(defines=defines):
                    subprocess.run([CXX, *flags, *defines, "-x", "c++", "-", "-o", str(binary)],
                                   input=harness(), text=True, check=True)
                    for mode in (None, "", "0", "1", "2", "3", "4", "02", "2x", "2 ", " 2", "03", "3x", "3 ", " 3",
                                 "04", "4x", "4 ", " 4", "5"):
                        for pump in (None, "0", "1"):
                            env = dict(os.environ)
                            for key, value in (("DS4_MI50_SUBMIT17", mode), ("DS4_FLOW_PUMP_WAIT", pump)):
                                if value is None:
                                    env.pop(key, None)
                                else:
                                    env[key] = value
                            idle = "-DTEST_SUPPORTED" in defines and mode in ("3", "4")
                            block = "-DTEST_SUPPORTED" in defines and mode in ("2", "3", "4")
                            rows = "512" if idle and mode == "4" else "768"
                            subprocess.run([str(binary), str(int(block)), str(int(pump != "0")), str(int(idle)), rows],
                                           cwd=tmp, timeout=10, check=True, env=env)


if __name__ == "__main__":
    unittest.main()
