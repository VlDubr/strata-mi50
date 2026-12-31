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
    int base, cancel_at, state[2]{}, steps[2]{};
    bool entered = false, left = false;
    int row(int slot, int expected, int next) {
        int i = slot - base;
        assert(entered && !left && i >= 0 && i < 2 && state[i] == expected);
        state[i] = next;
        return i;
    }
    bool can_pipe_multi() { return true; }
    bool pipe_multi_enter(std::string&) { assert(!entered); entered = true; return true; }
    bool step_multi_begin(int slot, int r0, int* seq, int* tok, int n, std::string&) {
        int i = row(slot, 0, 1);
        assert(n == 1 && r0 == i && *seq == 5+i && *tok == 100*i + steps[i] + 1);
        return true;
    }
    bool step_multi_finish(int slot, std::string&) { ++steps[row(slot, 1, 2)]; return true; }
    int sample_multi_pipe(int slot, int j, float, float, int, float, uint64_t, uint64_t counter) {
        int i = row(slot, 2, 3);
        assert(!j && counter + 1 == (uint64_t)steps[i]);
        if ((i ? -steps[i] : steps[i]) == cancel_at) in.cancelled = 11;
        return 100*i + steps[i] + 1;
    }
    bool sample_multi_pipe_batch(int, const strata::ds4::Model::PipeSample*, int, int*, std::string&) {
        std::abort();
    }
    bool pipe_multi_release(int slot, std::string&) { row(slot, 3, 0); return true; }
    bool pipe_multi_leave(std::string&) {
        assert(entered && !left && !state[0] && !state[1]);
        left = true;
        return true;
    }
    bool gpu_dirty(std::string&) { return false; }
    int seq_pos(int s) { return steps[s-5]; }
    int max_context() { return 1000; }
};

int cpipe_k_cfg() { return 2; }
bool pipe_sample_batch_enabled() { return true; }
void die_gpu_fatal(std::string&) { std::abort(); }
void penalties(const Req&) {}
std::string stat_text(...) { return "STAT"; }

// Enter after the ordinary first token has already been printed on both streams.
void run(int limit, int budget, int expected, int cancel_at = 0, bool during_prefill = true,
         bool pending = false) {
    Input in;
    Model m{in, during_prefill ? 2 : 0, cancel_at};
    Act a{}, b{};
    std::vector<Act*> acts{&a, &b}, need = acts, read_line;
    for (int i = 0; i < 2; ++i) {
        acts[i]->r.rid = i+10;
        acts[i]->seq = i+5;
        acts[i]->tok = 100*i+1;
        acts[i]->limit = limit;
    }
    const int nn = 2, lines_taken = 0, n0 = 0, busy_t1 = 0, busy_s = 0, busy_io = 0;
    const size_t n_answer = 2;
    std::atomic<int> lines_posted{pending};
    std::vector<int> eos, tried(2);
    std::string err;
    int busy_n = 2, extra = budget-1;
    int* remaining = budget ? &extra : nullptr;
    const auto cancel_all = [] { std::abort(); };
    [&] {
        // RING
    }();
    assert(m.entered == (expected > 0) && m.entered == m.left);
    if (!expected) { assert(busy_n == 2 && extra == budget-1); return; }
    // STOP during the second sample leaves cohort 0 one step ahead.
    const int skew = cancel_at < 0;
    assert(busy_n == 2*expected - skew && (!remaining || extra == budget-expected));
    for (int i = 0; i < 2; ++i) {
        const int n = expected - i*skew;
        assert(m.steps[i] == n && acts[i]->produced == n);
        assert(acts[i]->counter == (uint64_t)n && acts[i]->tok == 100*i + n + 1);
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
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class PairPipeTest(unittest.TestCase):
    def test_round_budget_and_drain(self):
        with tempfile.TemporaryDirectory(prefix='strata-pair-pipe-') as tmp:
            binary = Path(tmp) / 'pair'
            subprocess.run([CXX, '-std=c++17', '-I', str(SOURCE), '-x', 'c++', '-', '-o', str(binary)],
                           input=harness(), text=True, check=True)
            result = subprocess.run([str(binary)], cwd=tmp, capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
