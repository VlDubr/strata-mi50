#!/usr/bin/env python3
"""Exercise the MI50 prompt scheduler with a C++17 compiler and no GPU.

Like test_prefetch_gate.py, compile the production code verbatim. Keep GEN
parsing, slot admission, event dispatch, cancellation, row selection and DONE
handling. Stub the model, prompt setup, serial feed and one decode round.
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
    src = (SOURCE / 'ds4_main.cpp').read_text(encoding='utf-8')

    def definition(signature):
        start = src.index(signature)
        indent = src[src.rfind('\n', 0, start) + 1:start]
        end = src.index('\n' + indent + '}', start)
        return src[start:src.index('\n', end + 1)]

    types = [definition(name) for name in ('struct Req {', 'struct Pic {', 'struct Prompt {',
                                            'std::vector<int> parse_ids(', 'bool parse_gen(')]
    state = src[src.index('struct Act {'):src.index('const auto round_turn =')]
    scheduler = src[src.index('const auto start_answer ='):src.index('const auto on_line =')]
    return '\n'.join([MODEL, *types, SETUP, definition('const auto finish_read ='), SERIAL,
                      state, DECODE, scheduler, definition('const auto on_line ='), DRIVER])


MODEL = r'''
#include "ds4_evt.hpp"
#include "ds4_marks.hpp"
#include "ds4_pick_rule.hpp"
#include "ds4_model.hpp"
#include <atomic>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <numeric>
#include <sstream>

struct Input {
    std::atomic<bool> stop_all{false};
    long long cancelled = -1;
    bool stopped(long long rid) const { return stop_all || rid == cancelled; }
    void forget(long long rid) { if (cancelled == rid) cancelled = -1; }
};

struct Model {
    Input& in;
    std::string mode;
    int slot = 0, logit = -1;
    std::vector<int> rows, slots, empty;
    int seq_count() const { return mode == "burst" ? 8 : 3; }
    int seq_bound() const { return slot; }
    void seq_bind(int s) { slot = s; }
    const auto& tokens() const { return empty; }
    const auto& seq_tokens(int) const { return empty; }
    int restorable(int64_t) const { return -1; }
    int dim() const { return 5120; }
    int prompt_chunk() const { return 128; }
    int pipeline_stages() const { return 4; }
    int read_piece_rows() const { return 0; }
    int feed_unit() const { return 32768; }
    int max_context() const { return 32768; }
    bool marks_inside(int, const std::vector<int64_t>&) const { return true; }
    void begin_request() {}
    void save_profile() {}
    void set_penalties(int, float, float, float) {}
    void set_images(std::initializer_list<int>) {}
    bool restore(int64_t) { return false; }
    int pos() const { return 0; }
    strata::ds4::Stats stats() const { return {}; }
    int sample(float, float, int, float, unsigned long long, unsigned long long) { return logit; }

    bool feed_prompt_batch(const std::vector<int>& seq, const std::vector<const int*>& ids,
                           const std::vector<int>& lengths,
                           const std::vector<std::vector<std::pair<int64_t, bool>>>& inner,
                           const std::function<bool(int)>& stopped,
                           const std::function<void(int, int)>& progress, std::string& err) {
        assert(seq.size() >= 2 && seq.size() == ids.size() && seq.size() == lengths.size());
        assert(inner.size() == seq.size());
        slots = seq;
        rows.clear();
        std::printf("BATCH");
        for (size_t i = 0; i < seq.size(); ++i) {
            assert(!stopped(i));
            if (lengths[i] < 512) assert(inner[i].empty());
            else {
                assert(lengths[i] == 8442 + ids[i][0]);
                assert(inner[i].size() == 1 && inner[i][0].first == lengths[i] - 512 && !inner[i][0].second);
            }
            rows.push_back(ids[i][0]);
            std::printf(" %d", rows.back());
        }
        std::puts("");
        if (mode == "fallback") return false;
        if (mode == "error") { err = "batch failure"; return false; }
        if (mode == "stop") in.cancelled = rows.front();
        for (size_t i = 0; i < seq.size(); ++i)
            if (!stopped(i)) progress(i, lengths[i] / 2);
        return true;
    }
    bool select_prompt_row(int row, std::string& err) {
        assert(slots.at(row) == slot && !in.stopped(rows.at(row)));
        if (mode == "bad-row" && !row) { err = "row failure"; return false; }
        logit = rows.at(row);
        return true;
    }
};
'''

SETUP = r'''
int main(int argc, char** argv) {
    assert(argc == 2);
    Input in;
    Model m{in, argv[1]};
    std::vector<Pic> held;
    // Only admission advances this clock. Engine::pump still times out when idle.
    double clock_ms = 0;
    const auto now_ms = [&] { return clock_ms; };
    const auto io_read_bytes = [] { return 0; };
    const auto settle_start = [] {};
    const auto settle_stop = [] {};
    const auto check_gpu_clean = [] {};
    const auto inject_fatal_now = [] { return false; };
    const auto gpu_fatal_text = [](const std::string&) { return false; };
    const auto die_gpu_fatal = [](const std::string&) { std::abort(); };
    const auto reset_or_die = [&] { std::printf("RESET %d\n", m.slot); };
    const auto prompt_begin = [&](Req& r, bool geni, const std::string&, Prompt& p) {
        p.t0 = now_ms();
        if (m.mode == "burst") clock_ms += 13;
        if (geni) p.pics.emplace_back();
        if (r.tail > 0) p.cuts.push_back({r.tail, false});
        if (r.shared > 0) p.cuts.push_back({r.shared, true});
        if (m.mode == "reuse" && r.rid == 1) p.from = p.done = 64;
        return true;
    };
    const auto prompt_end = [](Prompt&) {};
'''

SERIAL = r'''
    const auto prompt_piece = [&](Req& r, const std::string& tag, auto stopped, Prompt& p, size_t n, auto) {
        if (stopped()) return finish_read(r, tag, p, false, true, "");
        assert(n >= r.ids.size() - p.done);
        std::printf("SERIAL %lld\n", r.rid);
        p.done = r.ids.size();
        p.next_cut = p.cuts.size();
        m.logit = r.ids.front();
        return true;
    };
'''

DECODE = r'''
    const auto round_turn = [&] {
        for (auto& a : acts) if (!a->reading) {
            assert(a->tok == a->r.rid && a->counter == 1);
            assert(a->P.done == a->r.ids.size() && a->P.next_cut == a->P.cuts.size());
            a->produced = 1;
            a->done = true;
        }
    };
'''

DRIVER = r'''
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "STOP 1") { in.cancelled = 1; continue; }
        ++lines_posted;
        if (m.mode == "burst" && lines_taken == 1) {
            // The second arrival runs inside the first turn's pump. The
            // remaining lines are already queued at 26 ms, before expiry.
            eng.add([&, line] {
                on_line(line);
                std::string next;
                while (std::getline(std::cin, next)) {
                    ++lines_posted;
                    eng.add([&, next] { on_line(next); }, kLine);
                }
            }, kTurn);
            break;
        }
        // Queue one arrival behind the first turn. Only the admission
        // window can collect it before the first prompt is read.
        if (line.rfind("late ", 0) == 0) eng.add([&, line] { on_line(line.substr(5)); }, kTurn);
        else on_line(line);
    }
    while (eng.pump(0)) {}
    assert(acts.empty() && read_line.empty() && waiting.empty() && !turn_queued);
    assert(std::all_of(seq_rid.begin(), seq_rid.end(), [](auto id) { return id == -1; }));
}
'''


def gen(rid, *, short=False, shared=False, image=False, size=None):
    n = size or (16 if short else 8442 + rid)
    meta = 'shared=128' if shared else f'tail={n - 512}'
    command = 'GENI' if image else 'GEN'
    file = ' pic' if image else ''
    return f'{command} 1 rid={rid} {meta}{file} ' + ','.join([str(rid)] * n)


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class AdmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix='strata-admission-')
        cls.addClassCleanup(temp.cleanup)
        cls.binary = Path(temp.name) / 'admission'
        subprocess.run([CXX, '-std=c++17', '-pthread', '-I', str(SOURCE),
                        '-x', 'c++', '-', '-o', str(cls.binary)], input=harness(), text=True, check=True)

    def check_run(self, lines, *, batches=(), serial=(), cancel=(), errors=(), resets=(),
                  mode='ok', enabled=True, window=5):
        env = {k: v for k, v in os.environ.items() if not k.startswith(('DS4_', 'STRATA_DS4_'))}
        env.update(STRATA_DS4_PROMPT_BATCH=str(int(enabled)), STRATA_DS4_PROMPT_BATCH_MS=str(window))
        result = subprocess.run([str(self.binary), mode], input='\n'.join(lines) + '\n', text=True,
                                capture_output=True, timeout=5, env=env, cwd=self.binary.parent)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        def rows(label):
            return [line.split()[1:] for line in result.stdout.splitlines() if line.startswith(label + ' ')]

        self.assertEqual([tuple(map(int, row)) for row in rows('BATCH')], list(batches))
        self.assertEqual([int(row[0]) for row in rows('SERIAL')], list(serial))
        self.assertEqual([int(row[0]) for row in rows('RESET')], list(resets))
        self.assertEqual([int(row[0]) for row in rows('ERR')], list(errors))
        expected = [int(x.split('rid=')[1].split()[0]) for x in lines if 'rid=' in x]
        self.assertCountEqual([(int(r[0]), int(r[1]), r[5]) for r in rows('DONE')],
                              [(rid, 0, 'cancel') if rid in cancel else (rid, 1, 'length') for rid in expected])
        lengths = {int(x.split('rid=')[1].split()[0]): x.split()[-1].count(',') + 1
                   for x in lines if 'rid=' in x}
        for batch in batches:
            for rid in batch:
                if rid not in cancel and rid not in serial:
                    self.assertIn([str(rid), str(lengths[rid]), str(lengths[rid])], [r[:3] for r in rows('PP')])

    def test_single_and_disabled(self):
        self.check_run([gen(1)], serial=(1,))
        self.check_run([gen(1), gen(2)], serial=(1, 2), enabled=False)

    def test_single_chunk_and_flow_threshold(self):
        self.check_run([gen(1, size=95), gen(2, size=96), gen(3, size=125)], serial=(1,), batches=[(2, 3)])
        self.check_run([gen(1, size=96), gen(2)], batches=[(1, 2)])

    def test_waiting_slots(self):
        self.check_run([gen(i) for i in range(1, 6)], batches=[(1, 2, 3), (4, 5)])

    def test_collect_during_turn(self):
        self.check_run([gen(1), 'late ' + gen(2)], batches=[(1, 2)])
        self.check_run([gen(1), 'late ' + gen(2)], window=0, serial=(1, 2))
        self.check_run([gen(1), 'late QUIT'], cancel=(1,), resets=(0,))

    def test_ready_lines_at_deadline(self):
        # Four 13 ms admissions exhaust the 50 ms window with four GEN
        # events still pending. No new wait is needed to pick them up.
        lines = [gen(i) for i in range(1, 9)]
        with self.subTest(window=50):
            self.check_run(lines, mode='burst', window=50, batches=[tuple(range(1, 9))])
        with self.subTest(window=0):
            self.check_run(lines, mode='burst', window=0, serial=(1,), batches=[tuple(range(2, 9))])
        with self.subTest(command='QUIT'):
            self.check_run(lines[:4] + ['QUIT'], mode='burst', window=50,
                           cancel=(1, 2, 3, 4), resets=(0, 1, 2, 3))

    def test_mixed(self):
        for first, mode in [(gen(1, short=True), 'ok'), (gen(1, shared=True), 'ok'),
                            (gen(1, image=True), 'ok'), (gen(1), 'reuse')]:
            with self.subTest(first=first[:40], mode=mode):
                self.check_run([first, gen(2), gen(3)], mode=mode, batches=[(2, 3)], serial=(1,))

    def test_stop(self):
        self.check_run([gen(1), 'STOP 1', gen(2)], cancel=(1,), resets=(0,), serial=(2,))
        self.check_run([gen(1), gen(2), 'STOP 1'], cancel=(1,), resets=(0,), serial=(2,))
        self.check_run([gen(1), gen(2), gen(3)], mode='stop', batches=[(1, 2, 3)], cancel=(1,), resets=(0,))

    def test_fallback_and_errors(self):
        pair = [gen(1), gen(2)]
        self.check_run(pair, mode='fallback', batches=[(1, 2)], serial=(1, 2))
        self.check_run(pair, mode='error', batches=[(1, 2)], cancel=(1, 2), errors=(1, 2), resets=(0, 1))
        self.check_run(pair, mode='bad-row', batches=[(1, 2)], cancel=(1,), errors=(1,), resets=(0,))


def dispatch_harness():
    """Run the actual worker loop with the producer ahead of all three readers."""
    src = (SOURCE / 'ds4_model.cu').read_text(encoding='utf-8')
    batch = src[src.index('bool prompt_batch('):]
    init = batch[batch.index('dispatch[i].store(0)'):batch.index('r.prompt_seq =')]
    worker = batch[batch.index('[&, di] {', batch.index('workers[di]->submit(')):]
    worker = worker[:worker.index('});') + 1]
    halt = src[src.index('bool halt_end(int di,'):]
    halt = halt[:halt.index('\n    }') + len('\n    }')]
    gate = next(line for line in src.splitlines() if 'if (run.allow_chunk &&' in line)
    return (DISPATCH.replace('@HALT@', halt).replace('@INIT@', init)
            .replace('@GATE@', gate).replace('@WORKER@', worker))


DISPATCH = r'''
#include <atomic>
#include <cassert>
#include <chrono>
#include <functional>
#include <string>
#include <thread>
#include <vector>

struct Run {
    int handoff_base = -1;
    std::vector<unsigned> seq;
    std::function<bool(int, int)> allow_chunk;
};

struct Pipeline {
    // Simulate one outstanding read plus a copy stream and a compute stream.
    struct Chunk {
        bool flow = true;
        size_t base = 1, n_read = 2;
        std::atomic<int> left{1};
        int copies = 0, *cs = &copies;
        Chunk* io = this;
        void wait_any(int) { assert(left == 1); left = 0; }
    } storage[4];
    Chunk* chunks[4]{&storage[0], &storage[1], &storage[2], &storage[3]};
    struct Device { int id = 0, computes = 0, *st = &computes; } devs[4];
    Chunk& fit(Chunk& c, size_t i) { assert(i == 1); return c; }
    void cudaSetDevice(int) {}
    void cudaStreamSynchronize(int* count) { ++*count; }
    const char* kHalted = "stopped";
    @HALT@

    void exercise(int stop_at, bool error) {
        // Complete two chunks, cancel inside a five-chunk row, skip an
        // entire row, then reuse the unissued tickets for the final row.
        constexpr size_t nr = 4;
        constexpr unsigned base = 100;
        Run runs[nr];
        std::atomic<int> dispatch[nr];
        std::atomic<bool> failed{false};
        std::string errors[4];
        std::vector<float> batch_logits(nr);
        struct { int vocab = 1; } g;
        int taken[4][nr]{}, restored[4]{}, finished[4]{};
        std::function<bool(int)> stopped = [&](int i) {
            return i == 2 || (i == 1 && taken[0][1] == stop_at);
        };
        for (size_t i = 0; i < nr; ++i) {
            Run& r = runs[i];
            r.seq.resize(i == 1 ? 5 : 2);
            @INIT@
        }
        const auto run_dev_chunks = [&](int di, Run& run, std::string& err) {
            const size_t i = &run - runs;
            if (i == 3) assert(restored[di] == 1);
            for (int k = 0; k < (int) run.seq.size(); ++k) {
                @GATE@
                ++taken[di][i];
            }
            return true;
        };
        const auto restore_prompt_stage = [&](int di, std::string& err) {
            assert(err.empty() && storage[di].left == 0);
            assert(storage[di].copies == 1 && devs[di].computes == 1);
            ++restored[di];
            if (error) err = "restore failed";
            return !error;
        };
        const auto finish_prompt_stage = [&](int di, Run&, float*, std::string&) {
            ++finished[di];
            return true;
        };
        for (size_t di = 0; di < 4; ++di) {
            // Run stage zero to completion first so every downstream
            // stage sees the cancellation before it reads the first ticket.
            auto work = @WORKER@;
            work();
        }
        assert(dispatch[1] == -stop_at - 1);
        if (error) {
            assert(failed && errors[0] == "restore failed" && dispatch[3] == 0);
            assert(!runs[3].allow_chunk(1, 1));  // a waiting reader must exit
            return;
        }
        assert(!failed && dispatch[0] == 2 && dispatch[2] == -1 && dispatch[3] == 2);
        assert(runs[3].handoff_base == 2 + stop_at);
        assert(runs[3].seq.front() == base + 3 + stop_at);
        for (int d = 0; d < 4; ++d) {
            assert(taken[d][0] == 2 && taken[d][1] == stop_at && !taken[d][2] && taken[d][3] == 2);
            assert(restored[d] == 1 && finished[d] == 2 && errors[d].empty());
        }
    }
};

int main() {
    for (int n = 1; n < 5; ++n) Pipeline{}.exercise(n, false);
    Pipeline{}.exercise(2, true);
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class DispatchTest(unittest.TestCase):
    def test_cancel_drain_and_reuse(self):
        with tempfile.TemporaryDirectory(prefix='strata-dispatch-') as tmp:
            binary = Path(tmp) / 'dispatch'
            subprocess.run([CXX, '-std=c++17', '-pthread', '-x', 'c++', '-', '-o', str(binary)],
                           input=dispatch_harness(), text=True, check=True)
            subprocess.run([str(binary)], cwd=tmp, timeout=5, check=True)


if __name__ == '__main__':
    unittest.main()
