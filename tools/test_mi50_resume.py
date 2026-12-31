#!/usr/bin/env python3
"""Run the MI50 prompt_batch resume path without GPUs (Linux or WSL).

CXX=g++ UBSAN=1 python3 tools/test_mi50_resume.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_resume.py
CXX=g++ TSAN=1 python3 tools/test_mi50_resume.py

Compile the full production method, prefill and decode workers, conversation
switching and restore-point bookkeeping. Stand in for GPU operations with
per-stage chunk traces and a deterministic token mapping.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get('CXX', 'c++')
SOURCE = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50'


def harness():
    src = (SOURCE / 'ds4_model.cu').read_text(encoding='utf-8')

    def between(first, after):
        start = src.index(first)
        return src[start:src.index(after, start)]

    return '\n'.join([
        HEADERS, between('struct Worker {', 'struct Group {'), 'struct Trial {',
        between('    int64_t pos = 0;\n    std::vector<int32_t> toks, ctoks;', '    std::vector<int> sq_base;'),
        between('    void seq_park()', '    void seq_point('),
        between('    void seq_bind(int s)', '    std::string gpu_reset_err_'),
        between('    Check* mark_room(', '    // checkpoint i of'),
        between('    struct Run {', '        void snaps('), '    };',
        DEVICE_STUBS.replace('@START@', between('if (qstate && run.p0.front()', 'c.n_file = 0;'))
                    .replace('@GATE@', between('if (run.allow_chunk &&', 'if (!chunk_go(k))')),
        between('    bool prompt_batch(', '\n#endif'), DRIVER,
    ])


HEADERS = r'''
#include "ds4_marks.hpp"
#include "ds4_prompt_gate.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
using namespace strata::ds4;

struct Chunk {
    bool flow = true, borrow = false, lm = false;
    int wire = 0, hits = 0, copies = 0, fills = 0, restores = 0;
    int ring_n = 0, spec_k = -1, n_spec = 0;
    size_t base = 0, n_read = 0, n_dma = 0, n_comp = 0;
    uint64_t it_spec = 0, it_spec_unused = 0;
};
'''

DEVICE_STUBS = r'''
    struct Layer { int dev = 0, nm = 1, pv_n = 4, n_slots = 4; };
    struct Device { int id = 0, st = 0; };
    std::vector<Layer> L{40};
    std::vector<Device> devs{4};
    std::vector<int> groups = std::vector<int>(4), imgs;
    std::vector<std::unique_ptr<Worker>> workers, prompt_workers;
    int decode_slot_base = 0;
    bool interleave = false;
    std::atomic<int> at_layer{0}, decoded{0};
    int jobs[4]{};
    std::vector<std::unique_ptr<Chunk>> chunks;
    struct { bool glm5 = false; int dim = 5120, nl = 40, n_mtp = 0, vocab = 1024; } g;
    struct { bool expert_cache = false; int max_context = 262144; } o;
    struct { int layer_ms = 0, tokens = 0; } st;
    bool pipe_active = false, prof_on = false, logits_all, prof_chunk, run_yields, halted;
    int chunk = 768, chunk_min = 96, kSnapN = 16, halt_k, halt_seen, n_logits, ticks = 0;
    int64_t mtp_fill = 0;
    unsigned win_seq = 0;
    std::vector<float> batch_logits;
    std::string kHalted = "stopped", gpu_reset_err_;
    std::mutex warm_mu, halt_mu;
    std::atomic<bool> flow_used{false}, halt{false}, yielding{false};
    std::atomic<int> chunk_rec[16]{};
    int chunk_done[16]{}, cudaSuccess = 0;
    int cudaSetDevice(int) { return cudaSuccess; }
    int cudaStreamSynchronize(int& stream) { ++stream; return cudaSuccess; }
    const char* cudaGetErrorString(int) { return "sync failed"; }
    int cudaEventQuery(int) { return cudaSuccess; }
    int ctok(int j, int t) { return j * 1024 + t; }
    int marks_cap() { return 4; }
    int yoco_layer() { return -1; }
    int head_nm() { return 1; }
    int env_tri(const char*) { return 0; }
    double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void seq_point(int) {}
    void cache_tick(int n) { ticks += n; }
    void cache_settle() {}
    void eg_stats() {}
    void warm_end() {}
    void plan_streams() {}
    bool pick_path(int) { return true; }
    bool prepare_prompt_events(int n, std::string&) { return n <= 16; }
    bool ensure_prompt_snapshots(size_t, std::string&) { return true; }
    bool restore_prompt_stage(int, std::string&) { return true; }
    bool finish_prompt_stage(int, Run&, float*, std::string&) { return true; }
    bool prompt_finish(std::string&) { return true; }

    Trial() {
        sqs.resize(4);
        for (int d = 0; d < 4; ++d) {
            chunks.emplace_back(new Chunk);
            workers.emplace_back(new Worker);
            workers.back()->start();
        }
    }
    ~Trial() {
        for (auto& w : prompt_workers) w->stop();
        for (auto& w : workers) w->stop();
    }

    bool decode_turn() {
        assert(!active_prompt_gate && decode_slot_base == 2);
        if (at_layer != 15) return true;   // the workers are still starting
        assert(sq_bound == 2 && pos == 1 && toks.at(0) == 71);
        for (auto& d : devs) assert(d.st > decoded);
        seq_bind(0);
        assert(pos == decoded && toks.size() == size_t(pos));
        for (int d = 0; d < 4; ++d) {
            assert(workers[d]->idle());
            workers[d]->submit([this, d] {
                assert(!active_prompt_gate && decode_slot_base == 2);
                ++jobs[d];
            });
        }
        for (auto& w : workers) w->wait();
        toks.push_back(90 + decoded);
        ctoks.push_back(ctok(pos, toks.back()));
        ++pos;
        n_logits = 2;
        return ++decoded < 2;
    }

    std::vector<int> trace[4][4];
    bool halt_end(int, std::string& err) { err = kHalted; return false; }
    bool run_dev_chunks(int di, Run& run, std::string& err) {
        const auto* qstate = &sqs[run.prompt_seq];
        auto& log = trace[di][run.prompt_seq];
        Chunk& c = *chunks[di];
        c.ring_n = 12 + 2 * di;
        const size_t items = 19 + 3 * di + run.prompt_seq;
        c.n_spec = 2 + di;
        @START@
        const size_t phase = log.size() * items % c.ring_n;
        assert(c.base == phase && c.n_read == phase && c.n_dma == phase && c.n_comp == phase);
        assert(c.it_spec == log.size() * c.n_spec && c.it_spec_unused == log.size());
        for (int k = 0; k < int(run.T.size()); ++k) {
            // As in flow_layer, speculate before deciding whether to dispatch.
            c.spec_k = k;
            c.it_spec += c.n_spec;
            @GATE@
            // Hold the producer inside a layer. Other stages reach the
            // production allow_chunk wait for the next transfer.
            if (interleave && run.prompt_seq == 1 && !k) {
                assert(active_prompt_gate);
                at_layer.fetch_or(1 << di);
                while (di == 0 && decoded < 2) {
                    prompt_poll();
                    if (run.failed->load()) return false;
                    std::this_thread::yield();
                }
                assert(n_logits == 1 && decode_slot_base == 0);
            }
            assert(run.p0[k] == std::accumulate(log.begin(), log.end(), 0));
            assert(qstate->ctoks.at(run.p0[k]) == ctok(run.p0[k], qstate->toks.at(run.p0[k])));
            assert(c.n_comp % c.ring_n == log.size() * items % c.ring_n);
            c.n_comp += items;
            ++c.it_spec_unused;
            log.push_back(run.T[k]);
            if (di == 1) std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        return true;
    }
'''

DRIVER = r'''
    using Marks = std::vector<std::pair<int64_t, bool>>;
    std::vector<int> ids[4] = {{}, std::vector<int>(3081, 7), std::vector<int>(1589, 96), std::vector<int>(3200, 11)};
    Marks marks[4] = {{}, {{2569, false}}, {{1077, true}}, {{2688, false}}};

    void run(std::vector<int> slots, std::vector<int> expected, int yield_at = -1, int cancel = -1) {
        std::vector<const int*> data;
        std::vector<int> lengths, consumed;
        std::vector<Marks> inner;
        for (int s : slots) {
            data.push_back(ids[s].data());
            lengths.push_back(int(ids[s].size()));
            inner.push_back(marks[s]);
        }
        const int bound = sq_bound;
        std::function<bool()> pause, decode;
        if (interleave) decode = [&] { return decode_turn(); };
        std::function<bool(int)> stopped;
        int checks = 0, stops = 0;
        if (yield_at >= 0) pause = [&] { return checks++ == yield_at; };
        if (cancel >= 0) stopped = [&](int row) { return row == cancel && stops++ >= 2; };
        std::string err;
        assert(prompt_batch(slots, data, lengths, inner, stopped, {}, err, pause, &consumed, decode));
        assert(err.empty() && consumed == expected && sq_bound == bound);
        for (size_t i = 0; i < slots.size(); ++i) {
            const int s = slots[i], n = consumed[i];
            assert(seq_pos(s) == n && seq_tokens(s).size() == size_t(n));
            for (auto& stage : trace)
                assert(std::accumulate(stage[s].begin(), stage[s].end(), 0) == n);
            seq_bind(s);
            assert(ctoks.size() == toks.size() && std::equal(toks.begin(), toks.end(), ids[s].begin()));
            for (int j = 0; j < n; ++j) assert(ctoks[j] == ctok(j, ids[s][j]));
            const bool done = n == lengths[i];
            assert(ck[1].pos == (done ? n - 1 : -1));
            assert(mk.size() == (done ? marks[s].size() : 0));
            for (size_t j = 0; j < mk.size(); ++j)
                assert(mk[j].pos == marks[s][j].first && mk[j].shared == marks[s][j].second);
        }
        seq_bind(bound);
    }
};

int main() {
    Chunk c;
    Trial::FlowCursor cursor;
    c.n_comp = 19;
    cursor.save(c);
    cursor.start(c);
    assert(c.n_comp == 0);   // a device with no ring
    {
        Trial t;
        t.seq_bind(1);
        t.run({1,3}, {617,0}, 1);
        std::string err;
        std::vector<int> consumed;
        // The currently bound answer must not alias a prompt's live Engram history.
        assert(!t.prompt_batch({1}, {t.ids[1].data()}, {3081}, {t.marks[1]}, {}, {}, err, {}, &consumed,
                               [] { return true; }));
        t.seq_bind(2);
        t.pos = 1;
        t.toks = {71};
        t.ctoks = {t.ctok(0, 71)};
        t.interleave = true;
        t.run({1,3}, {3081,3200});
        assert(t.decoded == 2 && t.decode_slot_base == 0);
        for (int n : t.jobs) assert(n == 2);
        t.seq_bind(0);
        assert(t.pos == 2 && (t.toks == std::vector<int>{90,91}));
        assert((t.ctoks == std::vector<int>{t.ctok(0, 90),t.ctok(1, 91)}));
    }
    {
        // A failed decode must release every worker and restore the binding.
        Trial t;
        t.interleave = true;
        std::string err;
        std::vector<int> consumed;
        auto fail = [&]() -> bool { t.seq_bind(2); throw 1; };
        assert(!t.prompt_batch({1}, {t.ids[1].data()}, {3081}, {t.marks[1]}, {}, {}, err, {}, &consumed, fail));
        assert(t.sq_bound == 0 && t.decode_slot_base == 0 && !err.empty() && t.gpu_reset_err_ == err);
        for (auto& w : t.prompt_workers) assert(w->idle());
    }
    for (int bound = 0; bound < 4; ++bound) {
        Trial t;
        t.seq_bind(bound);
        t.run({1,3,2}, {0,0,0}, 0);
        t.run({1,3,2}, {617,0,0}, 1);

        // A divergent prefix must be rejected before touching any slot.
        std::string err;
        std::vector<int> consumed;
        ++t.ids[1][0];
        assert(!t.prompt_batch({1}, {t.ids[1].data()}, {3081}, {t.marks[1]}, {}, {}, err, {}, &consumed));
        --t.ids[1][0];

        t.run({1,3,2}, {1851,0,0}, 2);
        t.run({1,3,2}, {3081,640,0}, 3);
        t.run({3,2}, {3200,0}, 4);
        t.run({2}, {530}, 1);
        t.run({2}, {1589});
        for (auto& stage : t.trace) {
            assert((stage[1] == std::vector<int>{617,617,617,617,613}));
            assert((stage[2] == std::vector<int>{530,530,529}));
            assert((stage[3] == std::vector<int>{640,640,640,640,640}));
        }
        assert(t.st.tokens == 3081 + 1589 + 3200 && t.ticks == t.st.tokens);
    }
    for (int victim : {0, 1}) {
        Trial t;
        t.run({1,3,2}, {617,0,0}, 1);
        t.run({1,3,2}, {victim == 0 ? 1851 : 3081, victim == 1 ? 1280 : 3200, 1589}, -1, victim);
    }
    // Reproduce the 3194 + 160 arrival with four or three chunks left.
    // The short run reuses all four workers and their ring counters.
    for (int blocks : {1, 2}) {
        Trial t;
        t.ids[1].resize(3194, 7);
        t.ids[2].resize(160);
        t.marks[2].clear();
        t.run({1}, {639 * blocks}, blocks);
        t.run({2}, {160});
        t.run({1}, {3194});
        for (auto& stage : t.trace)
            assert((stage[1] == std::vector<int>{639,639,639,639,638}));
    }
    // A restore point at or inside the first chunk pins the row until completion.
    for (int first : {616, 617}) {
        Trial t;
        t.marks[1] = {{first, true}, {2569, false}};
        t.run({1,3}, {3081,0}, 1);
    }
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class ResumeTest(unittest.TestCase):
    def test_prompt_batch_resume(self):
        flags = ['-std=c++17', '-pthread', '-I', str(SOURCE)]
        if os.environ.get('TSAN') == '1':
            flags += ['-fsanitize=thread', '-fno-pie', '-no-pie']
        elif os.environ.get('UBSAN') == '1':
            flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
        with tempfile.TemporaryDirectory(prefix='strata-resume-') as tmp:
            binary = Path(tmp) / 'resume'
            subprocess.run([CXX, *flags, '-x', 'c++', '-', '-o', str(binary)],
                           input=harness(), text=True, check=True)
            subprocess.run([str(binary)], cwd=tmp, timeout=10, check=True)


if __name__ == '__main__':
    unittest.main()
