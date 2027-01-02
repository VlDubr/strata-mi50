#!/usr/bin/env python3
"""Run the production two-cohort decode loop against a strict CPU slot model."""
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
    req = src.index('struct Req {')
    start = src.index('const int k_cfg =', src.index('const auto round_turn ='))
    end = src.index('std::vector<int> sv, tv;', start)
    return (TEST.replace('// REQUEST', src[req:src.index('\n};', req) + 3])
            .replace('// RING', src[start:end]))


TEST = r'''
#include "ds4_model.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>

// REQUEST
struct Act {
    Req r;
    size_t input_left = 0;
    int seq, tok, limit, produced = 1;
    bool reading = false, done = false, cool = false;
    uint64_t counter = 0;
    std::vector<int> got;
};
struct Input {
    std::atomic<bool> stop_all{false};
    long long cancelled = -1;
    bool stopped(long long rid) const { return cancelled == rid; }
};
struct Model {
    Input& in;
    int base, cancel_at, count;
    bool batch;
    int state[2]{}, steps[2]{};
    int prior[3]{};  // already emitted before this turn
    bool entered = false, left = false;
    int row(int slot, int expected, int next) {
        int i = slot - base;
        assert(entered && !left && i >= 0 && i < 2 && state[i] == expected);
        state[i] = next;
        return i;
    }
    bool can_pipe_multi() { return true; }
    int verify_max() const { return 16; }
    bool step_prefix17_begin(int, int, const int*, const int*, int, int, std::string&) {
        assert(false); return false;
    }
    bool pipe_multi_enter(std::string&) { assert(!entered); entered = true; return true; }
    bool step_multi_begin(int slot, int r0, int* seq, int* tok, int n, std::string&) {
        int i = row(slot, 0, 1);
        assert(n == (i ? count-1 : 1) && r0 == i);
        for (int j = 0; j < n; ++j) {
            assert(seq[j] == 5+i+j && tok[j] == 100*(i+j) + prior[i+j] + steps[i] + 1);
        }
        return true;
    }
    bool step_multi_finish(int slot, std::string&) { ++steps[row(slot, 1, 2)]; return true; }
    int sample_multi_pipe(int slot, int j, float, float, int, float, uint64_t, uint64_t counter) {
        int i = row(slot, 2+j, 3+j);
        assert((!i ? !j : j < count-1) && counter + 1 == (uint64_t)(prior[i+j] + steps[i]));
        assert(!i || count == 2 || !batch);
        if ((i ? -steps[i] : steps[i]) == cancel_at) in.cancelled = 11;
        return 100*(i+j) + prior[i+j] + steps[i] + 1;
    }
    bool sample_multi_pipe_batch(int slot, const strata::ds4::Model::PipeSample* picks,
                                 int n, int* tokens, std::string&) {
        int i = row(slot, 2, 2+n);
        assert(i == 1 && batch && count == 3 && n == 2);
        for (int j = 0; j < n; ++j) {
            assert(picks[j].counter + 1 == (uint64_t)(prior[i+j] + steps[i]));
            tokens[j] = 100*(i+j) + prior[i+j] + steps[i] + 1;
        }
        return true;
    }
    bool pipe_multi_release(int slot, std::string&) {
        row(slot, slot == base ? 3 : count+1, 0);
        return true;
    }
    bool pipe_multi_leave(std::string&) {
        assert(entered && !left && !state[0] && !state[1]);
        left = true;
        return true;
    }
    bool gpu_dirty(std::string&) { return false; }
    int seq_pos(int s) { return prior[s-5] + steps[s != 5]; }
    int max_context() { return 1000; }
};

int cpipe_k_cfg() { return -1; }  // auto: even a triple has only two free transfer slots
bool pipe_sample_batch_enabled() { return true; }
void die_gpu_fatal(std::string&) { std::abort(); }
void penalties(const Req&) {}
std::string stat_text(...) { return "STAT"; }

// Enter after the ordinary first token has already been printed on every stream.
void run(int limit, int budget, int expected, int cancel_at = 0, bool during_prefill = true,
         bool pending = false, int short_limit = 0, bool batch = true, bool ongoing = false) {
    Input in;
    const int nn = short_limit ? 3 : 2;
    const bool pair17 = true;  // split only with nine or ten rows and no parked prefill
    const int prefix17 = 0, nseq = 8;
    const bool follow17 = false, prefix_split17 = false;
    Model m{in, during_prefill ? 2 : 0, cancel_at, nn, batch};
    if (ongoing) {
        m.prior[0] = 96;
        m.prior[1] = short_limit ? 16 : 0;
    }
    Act a{}, b{}, c{};
    std::vector<Act*> acts{&a, &b};
    if (short_limit) acts.push_back(&c);
    std::vector<Act*> need = acts, read_line;
    for (int i = 0; i < nn; ++i) {
        acts[i]->r.rid = i+10;
        acts[i]->seq = i+5;
        acts[i]->counter = m.prior[i];
        acts[i]->produced += m.prior[i];
        acts[i]->tok = 100*i + m.prior[i] + 1;
        acts[i]->limit = i == 2 ? short_limit : limit;
    }
    if (!batch) { c.r.pen_n = -1; c.r.pen_repeat = 1.1f; }
    const int lines_taken = 0, n0 = m.prior[0] + m.prior[1], busy_t1 = 0, busy_s = 0, busy_io = 0;
    const size_t n_answer = nn;
    std::atomic<int> lines_posted{pending};
    std::vector<int> eos, tried(nn);
    std::string err;
    int busy_n = n0 + nn, extra = budget-1;
    int* remaining = budget ? &extra : nullptr;
    const auto cancel_all = [] { std::abort(); };
    const auto stop_pending17 = [] { return false; };
    const auto next_input = [](Act& a) { assert(!a.input_left); return false; };
    [&] {
        // RING
    }();
    assert(m.entered == (expected > 0) && m.entered == m.left);
    if (!expected) { assert(busy_n == n0 + nn && extra == budget-1); return; }
    // STOP or a shorter output in cohort 1 leaves cohort 0 one step ahead.
    const int skew = cancel_at < 0 || (short_limit == expected && short_limit < limit);
    assert(busy_n == n0 + nn*expected - (nn-1)*skew && (!remaining || extra == budget-expected));
    for (int i = 0; i < nn; ++i) {
        const int n = expected - (i ? skew : 0);
        const int total = m.prior[i] + n;
        assert(m.steps[i != 0] == n && acts[i]->produced == total);
        assert(acts[i]->counter == (uint64_t)total && acts[i]->tok == 100*i + total + 1);
    }
}

int main() {
    run(32, 64, 31);       // leave the final token for ordinary EOS/limit handling
    run(128, 64, 64);
    run(128, 4, 4);
    run(128, 2, 2);
    run(128, 1, 0);        // no budget left after the first token
    run(128, 64, 3, 3);    // STOP of cohort 1 while cohort 0 samples
    run(128, 64, 4, -3);   // STOP after cohort 0 has already relaunched
    run(128, 0, 0);        // pre-existing answer, no pair permission
    run(128, 64, 0, 0, true, true);  // new input queued
    run(32, 0, 31, 0, false);       // normal decode still uses slots 0 and 1
    run(128, 4, 4, 0, true, false, 0, true, true);  // one ongoing stream and one new stream
    for (bool batch : {false, true}) {
        run(32, 64, 31, 0, true, false, 32, batch);
        run(128, 4, 4, 0, true, false, 32, batch);
        run(128, 64, 8, 0, true, false, 8, batch);
        run(128, 64, 3, 3, true, false, 32, batch);
        run(128, 64, 0, 0, true, true, 32, batch);
        run(128, 4, 4, 0, true, false, 32, batch, true);  // two ongoing streams and a guest
        run(128, 4, 3, 0, true, false, 3, batch, true);   // guest drains first
    }
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class PairPipeTest(unittest.TestCase):
    def test_round_budget_and_drain(self):
        flags = ['-std=c++17', '-I', str(SOURCE)]
        if os.environ.get('UBSAN') == '1':
            flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
        with tempfile.TemporaryDirectory(prefix='strata-pair-pipe-') as tmp:
            binary = Path(tmp) / 'pair'
            subprocess.run([CXX, *flags, '-x', 'c++', '-', '-o', str(binary)],
                           input=harness(), text=True, check=True)
            result = subprocess.run([str(binary)], cwd=tmp, capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
