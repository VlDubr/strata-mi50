"""Run ds4_main's compact-row admission, round_turn and release with a host model.

CXX=g++ UBSAN=1 python3 -B tools/test_mi50_short17.py
CXX=clang++ UBSAN=1 python3 -B tools/test_mi50_short17.py

As in test_mi50_admission, compile the scheduler source verbatim. Start at eight
ready answers, drive turns directly and observe both model input and wire output.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50'
CXX = os.environ.get('CXX', 'c++')


def harness():
    src = (SOURCE / 'ds4_main.cpp').read_text(encoding='utf-8')

    def definition(signature):
        start = src.index(signature)
        indent = src[src.rfind('\n', 0, start) + 1:start]
        end = src.index('\n' + indent + '}', start)
        return src[start:src.index('\n', end + 1)]

    types = [definition(s) for s in ('struct Req {', 'struct Pic {', 'struct Prompt {',
                                     'std::vector<int> parse_ids(', 'bool parse_gen(',
                                     'static int cpipe_k_cfg()', 'static bool pipe_sample_batch_enabled()')]
    state = src[src.index('struct Act {'):src.index('const auto start_answer =')]
    return '\n'.join([MODEL, *types, SETUP, state, definition('const auto admit_short ='), DRIVER])


MODEL = r"""
#include "ds4_marks.hpp"
#include "ds4_save16.hpp"
#include "ds4_pick_rule.hpp"
#include "ds4_model.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>

struct Input {
    std::atomic<bool> stop_all{false};
    std::atomic<uint64_t> stop_epoch{0};
    std::mutex mu;
    std::vector<long long> stop_rids;
    bool stopped(long long id) const {
        return stop_all || std::find(stop_rids.begin(), stop_rids.end(), id) != stop_rids.end();
    }
    void forget(long long id) {
        stop_rids.erase(std::remove(stop_rids.begin(), stop_rids.end(), id), stop_rids.end());
    }
};

struct Model {
    std::string mode;
    int slot = 3;
    bool pipe = true, entered = false;
    int seq_count() const { return 8; }
    int short_seq_count() const { return mode == "disabled" ? 0 : 2; }
    // Reduce capacity in one test so the capacity guard is reachable before batch_min.
    int short_seq_capacity() const { return mode == "tiny" ? 5 : 288; }
    bool reset_short_seq(int s, std::string&) {
        assert(!entered && slot == s && s >= 8 && s < 10);
        std::printf("RESET %d\n", s);
        if (mode == "reset-fail" || (mode == "reuse-fail" && position[s])) return false;
        position[s] = 0;
        return true;
    }
    int seq_bound() const { return slot; }
    void seq_bind(int s) { assert(!entered); slot = s; }
    int read_piece_rows() const { return 0; }
    int prompt_chunk() const { return 768; }
    int pipeline_stages() const { return 4; }
    int feed_unit() const { return 262144; }
    int max_context() const { return 262144; }
    int dim() const { return 5120; }
    int vocab() const { return 4096; }
    bool marks_inside(int, const std::vector<int64_t>&) const { return true; }
    strata::ds4::Stats stats() const { assert(!entered); return {}; }
    void set_penalties(int, float, float, float) {}
    bool gpu_dirty(std::string&) const { return false; }
    bool can_pipe_multi() const { return pipe; }
    bool can_prefix17() const {
        const char* p = std::getenv("DS4_MI50_PREFIX17");
        return pipe && !spec_on && p && (!std::strcmp(p,"2") || !std::strcmp(p,"4"));
    }
    // MOCK_SPEC: the engine drafts. A window large enough that nine or ten
    // rows still have room to draft, so only the scheduler can prevent it.
    bool spec_on = std::getenv("MOCK_SPEC") != nullptr;
    int verify_max() const { return spec_on ? 64 : (mode == "narrow" ? 11 : 16); }
    int draft_block() const { return spec_on ? 4 : 0; }
    bool spec_together() const { return spec_on; }
    // The driver's view of acts: a compact or prompt-feeding row can join this step.
    std::function<bool()> compact_live;
    bool can_draft_multi(const int* sv, int n) {
        assert(spec_on && !compact_live());
        for (int i = 0; i < n; ++i) assert(sv[i] >= 0 && sv[i] < 8);
        return false;   // (one conversation at a time through draft)
    }
    template<class... A> bool draft_multi(A&&...) { std::abort(); }
    // Drafts none: the round goes on as a plain or pipe step, tokens unchanged.
    bool draft(int, std::vector<int>& out, std::vector<float>& conf, std::string&) {
        assert(spec_on && !compact_live() && slot >= 0 && slot < 8);
        std::printf("DRAFT %d\n", slot);
        out.clear();
        conf.clear();
        return true;
    }
    template<class... A> bool step_multi_spec(A&&...) { std::abort(); }
    template<class... A> bool verify_multi(A&&...) { std::abort(); }

    // Each emitted token identifies both its sequence and sampling counter.
    int position[10]{};
    int seq_pos(int s) const { return position[s]; }
    int pos() const { return seq_pos(slot); }
    std::function<void()> interrupt;
    void feed(int s, int t) {
        assert(s >= 0 && s < 10);
        ++position[s];
        if (s >= 8) assert(position[s] <= short_seq_capacity());
        std::printf("FEED %d %d\n", s, t);
        if (mode == "early" && s == 0 && position[s] == 1) interrupt();
        if (mode == "stop-first" && s == 0 && position[s] == 1) interrupt();
        if (mode == "stop-second" && s == 2 && position[s] == 1) interrupt();
        if (mode == "restart" && s == 0 && position[s] == 4) interrupt();
        if (s == (mode == "initial" ? 0 : 8) && position[s] == (mode == "third" ? 6 : 2)) interrupt();
    }
    int pick(int s, uint64_t seed, uint64_t counter) {
        assert(seed == (uint64_t)s+1);
        std::printf("PICK %d %llu\n", s, (unsigned long long)counter);
        if (mode == "eos" && s == 8 && counter == 1) return 2;
        return (s+1)*100 + (int)counter;
    }
    std::vector<int> plain;
    bool step_multi(int* ss, int* ts, int n, std::string&) {
        assert(!entered);
        std::printf("PLAIN %d\n", n);
        plain.assign(ss, ss+n);
        for (int i=0; i<n; ++i) feed(ss[i], ts[i]);
        return true;
    }
    int sample_multi(int i, float, float, int, float, uint64_t seed, uint64_t c) {
        return pick(plain.at(i), seed, c);
    }
    struct Cohort { std::vector<int> seq, tok; bool finished = false, prefix = false; int first = -1; } live[4];
    bool pipe_multi_enter(std::string&) {
        assert(!entered);
        entered = true;
        std::puts("ENTER");
        return true;
    }
    bool step_multi_begin(int c, int first, int* ss, int* ts, int n, std::string&) {
        assert(c >= 0 && c < 4 && first >= 0 && n > 0 && first + n <= verify_max());
        assert(entered && live[c].seq.empty());
        for (auto& a : live) {
            if (a.seq.empty()) continue;
            assert(first + n <= a.first || a.first + (int)a.seq.size() <= first);
            for (int i = 0; i < n; ++i)
                assert(std::find(a.seq.begin(), a.seq.end(), ss[i]) == a.seq.end());
        }
        live[c].first = first;
        std::printf("GROUP %d %d\n", first, n);
        std::printf("BEGIN %d\n", c);
        live[c].seq.assign(ss, ss+n);
        live[c].tok.assign(ts, ts+n);
        return true;
    }
    bool step_prefix17_begin(int c, int first, const int* ss, const int* ts, int n, int width, std::string& err) {
        assert(can_prefix17() && n >= 1 && n <= 2 && first >= 7);
        assert(width == 1 || width == 2 || width == 4);
        assert(width <= std::atoi(std::getenv("DS4_MI50_PREFIX17")));
        int rows[8], ids[8];
        for (int i=0; i<n; ++i) {
            assert(ss[i] >= 8 && ss[i] < 10 && (!i || ss[0] != ss[1]));
            for (int j=0; j<width; ++j) {
                rows[i*width+j] = ss[i];
                ids[i*width+j] = ts[i*width+j];
            }
        }
        if ((mode == "fail-first" && first == 8) || (mode == "fail-second" && first == 10)) {
            err = "injected prefix launch failure";
            return false;
        }
        std::printf("PREFIX %d %d %d\n", first, n, width);
        if (!step_multi_begin(c, first, rows, ids, n*width, err)) return false;
        live[c].prefix = true;
        return true;
    }
    bool step_multi_finish(int c, std::string&) {
        auto& a = live[c];
        assert(entered && !a.seq.empty() && !a.finished);
        if (mode == "fail-finish" && a.prefix && a.first == 10) return false;
        a.finished = true;
        for (size_t i=0; i<a.seq.size(); ++i) feed(a.seq[i], a.tok[i]);
        return true;
    }
    int sample_multi_pipe(int c, int i, float, float, int, float, uint64_t seed, uint64_t k) {
        assert(live[c].finished && !live[c].prefix);
        return pick(live[c].seq.at(i), seed, k);
    }
    bool sample_multi_pipe_batch(int c, const strata::ds4::Model::PipeSample* p, int n,
                                 int* out, std::string&) {
        assert(live[c].finished && !live[c].prefix && (int)live[c].seq.size() == n);
        std::printf("BATCH %d\n", c);
        for (int i=0; i<n; ++i) out[i] = pick(live[c].seq.at(i), p[i].seed, p[i].counter);
        return true;
    }
    bool pipe_multi_release(int c, std::string&) {
        assert(live[c].finished);
        live[c] = {};
        return true;
    }
    bool pipe_multi_leave(std::string&) {
        assert(entered);
        if (mode.rfind("fail-", 0) == 0) {
            // An enqueue/finish error takes the emergency leave path.
            for (auto& a : live) a = {};
            std::puts("CLEANUP");
        }
        for (auto& a : live) assert(a.seq.empty());
        entered = false;
        std::puts("LEAVE");
        return true;
    }
};
"""


SETUP = r"""
int main(int argc, char** argv) {
    assert(argc == 2);
    Model m{argv[1]};
    Input in;
    std::vector<Pic> held;
    strata::ds4::save16::Spill spill;
    bool quit = false, staging_lines = false, spec = m.spec_on;
    int g_spec_depth = spec ? 4 : 0;
    float conf_min = 0;
    std::vector<int> eos{2};
    auto dspark_cum_default = [](Model&) { return 0.f; };
    // Cohorts can drain one step apart, leaving a single answer at the end.
    auto round = [](Model& m, int tok, int room, bool try_spec, float, float, float, int, float,
                    uint64_t seed, unsigned long long& counter, std::vector<int>& got,
                    int&, int&, std::string&, float) {
        assert(room > 0 && !m.entered && got.empty());
        assert(!try_spec || m.slot < 8);   // a compact row never drafts, even alone
        m.feed(m.slot, tok);
        got.push_back(m.pick(m.slot, seed, counter++));
        return true;
    };
    auto die_gpu_fatal = [](auto&&...) { std::abort(); };
    auto check_gpu_clean = [] {};
    auto stat_text = [](auto&&...) { return std::string("STAT"); };
    auto now_ms = [] { static double ms = 0; return ++ms; };
    auto io_read_bytes = [] { return 0; };
"""


DRIVER = r"""
    for (int i=0; i<8; ++i) {
        auto a = std::make_unique<Act>();
        a->seq = i;
        a->r.seed = a->r.rid = seq_rid[i] = i+1;
        a->r.ids = {42};
        a->tok = (i+1)*100;
        a->counter = 1;
        a->limit = m.mode == "near" && i == 0 ? 63 : 70;
        acts.push_back(std::move(a));
    }
    m.compact_live = [&] {
        return std::any_of(acts.begin(), acts.end(), [](const std::unique_ptr<Act>& a) {
            return (a->seq >= 8 || a->input_left) && !a->done && !a->reading;
        });
    };
    for (std::string line; std::getline(std::cin, line);) {
        waiting.push_back(line);
        ++lines_taken;
        ++lines_posted;
    }
    std::deque<std::string> incoming;
    if (m.mode == "initial") {
        incoming.swap(waiting);
        lines_posted = lines_taken = 0;
    }
    admit_short();
    assert(m.slot == 3);
    std::printf("ADMITTED %d\n", short_live);
    if (m.mode == "plain") m.pipe = false;
    if (m.mode == "solo") for (int rid=1; rid<=8; ++rid) in.stop_rids.push_back(rid);
    m.interrupt = [&] {
        if (m.mode == "stop" || m.mode == "stop-first" || m.mode == "stop-second") {
            in.stop_rids.push_back(m.mode == "stop-second" ? 10 : 9);
            ++in.stop_epoch;
        } else if (m.mode == "arrival" || m.mode == "initial" || m.mode == "early" || m.mode == "restart" ||
                   m.mode == "second" || m.mode == "third") {
            assert(m.entered);
            // second: the next request of a burst, while the first compact row decodes
            if (m.mode == "second") incoming.push_back("GEN 2 rid=10 seed=10 32,33");
            else if (m.mode != "initial") incoming.push_back("GEN 2 rid=11 seed=11 32,33");
            // A second signal can arrive before this turn drains the first.
            lines_posted = lines_taken + incoming.size();
            std::puts("POST");
        }
    };
    for (int turns=0; !acts.empty(); ++turns) {
        assert(turns < 150);
        round_turn();
        assert(!m.entered);
        while (lines_posted > lines_taken) {
            ++lines_taken;
            waiting.push_back(incoming.front());
            incoming.pop_front();
            std::puts("TAKEN");
        }
        finish_done(false);
        admit_short();
    }
    assert(!short_live && m.seq_bound() < 8);
    for (long long r : seq_rid) assert(r == -1);
    std::printf("BUSY %lld\n", busy_n);
    for (auto& line : waiting) std::printf("WAIT %s\n", line.c_str());
}
"""


def gen(rid, ids, limit, keys=''):
    return f'GEN {limit} rid={rid} seed={rid} {keys} ' + ','.join(map(str, ids))


@unittest.skipUnless(shutil.which(CXX), 'needs a C++17 compiler')
class Short17(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.binary = Path(tmp.name) / 'short17'
        flags = ['-std=c++17', '-pthread', '-g']
        if os.environ.get('UBSAN') == '1':
            flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
        subprocess.run([CXX, *flags, '-I', str(SOURCE), '-x', 'c++', '-', '-o', str(cls.binary)],
                       input=harness(), text=True, check=True, timeout=120)

    def simulate(self, *requests, mode='pipe', batch=True, cohorts='auto', rounds=32, pair=False, spec=False,
                 width=None, split=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith(('DS4_', 'STRATA_DS4_', 'MOCK_'))}
        env['DS4_MI50_PAIR17'] = str(int(pair))
        if split is not None:
            env.update(DS4_MI50_PREFIX_SPLIT17=str(split), DS4_MI50_SHORT17="1")
        if width is not None:
            env['DS4_MI50_PREFIX17'] = str(width)
        if spec:
            env['MOCK_SPEC'] = '1'
        env.update(STRATA_DS4_PROMPT_BATCH='1', STRATA_DS4_SHORT_ROUNDS=str(rounds),
                   DS4_MI50_SIDE17='1', DS4_CPIPE_K=cohorts, DS4_PIPE_SAMPLE_BATCH=str(int(batch)))
        result = subprocess.run([str(self.binary), mode], env=env, text=True,
                                input=''.join(req + '\n' for req in requests), cwd=self.binary.parent,
                                capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout[-500:])
        self.lines = result.stdout.splitlines()
        self.assertNotIn('ERR', result.stdout)
        self.assertEqual(self.values('BUSY'), [sum(x.startswith('T ') for x in self.lines)])
        if mode.startswith("fail-"):
            self.assertEqual(self.lines.count("CLEANUP"), 1)
            self.assertEqual(self.lines.count("ENTER"), self.lines.count("LEAVE"))
            for rid in range(1, 11):
                self.assertEqual(len([s for s in self.lines if s.startswith(f"DONE {rid} ")]), 1)
                self.assertTrue(any(s.startswith(f"DONE {rid} ") and " cancel " in s for s in self.lines))
            return []
        for rid in range(1, 9):
            count = 0 if mode == 'solo' else 63 if mode == 'near' and rid == 1 else 70
            self.assertEqual(self.values('T', rid), list(range(100 * rid, 100 * rid + count)))
            self.assertEqual(self.values('PICK', rid - 1), list(range(1, count)))
            self.assertEqual(self.values('FEED', rid - 1), self.values('T', rid)[:-1])
            self.done(rid, count, 1, 'length' if count else 'cancel')
        return [s[5:] for s in self.lines if s.startswith('WAIT ')]

    def values(self, name, key=None):
        prefix = name + ' ' + ('' if key is None else str(key) + ' ')
        return [int(s[len(prefix):]) for s in self.lines if s.startswith(prefix)]

    def done(self, rid, n, size, reason):
        rows = [s.split() for s in self.lines if s.startswith(f'DONE {rid} ')]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2:4], [str(n), str(size)])
        self.assertEqual(rows[0][6:], [reason, '0', '0', '0', '0', '0'])

    def compact(self, rid, ids, output, reason='length'):
        self.assertEqual(self.values('T', rid), output)
        self.assertEqual(self.values('FEED', rid - 1), ids + output[:-1])
        self.assertEqual(self.values('PICK', rid - 1), list(range(len(output))))
        self.done(rid, len(output), len(ids), reason)
        events = [s.split() for s in self.lines if s.startswith(
            (f'PP {rid} ', f'T {rid} ', f'DONE {rid} ', f'PICK {rid - 1} ', f'FEED {rid - 1} '))]
        self.assertEqual([e[0] for e in events], ['FEED'] * len(ids) + ['PP', 'PICK', 'T'] +
                         ['FEED', 'PICK', 'T'] * (len(output) - 1) + ['DONE'])
        self.assertEqual(events[len(ids)][2:4], [str(len(ids))] * 2)

    def test_two_prompts_and_ordinary_rows(self):
        a, b = [2, 34, 30, 2], [15, 2]
        for mode, batch, k in [('pipe', True, 'auto'), ('pipe', False, '2'), ('plain', True, '4')]:
            with self.subTest(mode=mode, batch=batch, cohorts=k):
                self.assertEqual(self.simulate(gen(9, a, 3), gen(10, b, 5),
                                               mode=mode, batch=batch, cohorts=k), [])
                self.assertEqual(self.values('RESET'), [8, 9])
                self.compact(9, a, [900, 901, 902])
                self.compact(10, b, [1000, 1001, 1002, 1003, 1004])
                if mode == 'plain':
                    self.assertIn('PLAIN 10', self.lines)
                    self.assertNotIn('ENTER', self.lines)
                else:
                    self.assertIn('ENTER', self.lines)
                    self.assertEqual(bool(self.values('BATCH')), batch)

    def test_rotate_pairs(self):
        ids = [2, 34, 30, 2, 11]
        for batch in (True, False):
            for two in (False, True):
                requests = [gen(9, ids, 12)]
                if two:
                    requests.append(gen(10, [5, 6], 4))
                with self.subTest(two=two, batch=batch):
                    self.assertEqual(self.simulate(*requests, batch=batch, pair=True), [])
                    groups = [tuple(map(int, x.split()[1:])) for x in self.lines if x.startswith("GROUP ")]
                    self.assertEqual(groups[:10], ([(k, 2) for k in (0, 2, 4, 6)] +
                                                   [(8, 2 if two else 1)]) * 2)
                    self.assertTrue(all(n <= 2 for _, n in groups))
                    self.compact(9, ids, list(range(900, 912)))
                    if two:
                        self.compact(10, [5, 6], list(range(1000, 1004)))

    def test_split_pair_rotation(self):
        for batch in (False, True):
            for x, y in ((2, 2), (2, 95), (3, 4), (5, 6), (84, 83), (83, 84), (95, 92), (95, 95)):
                with self.subTest(x=x, y=y, batch=batch):
                    a, b = list(range(5, 5+x)), list(range(120, 120+y))
                    requests = (gen(9, a, 1), gen(10, b, 3))
                    self.assertEqual(self.simulate(*requests, batch=batch, pair=True, width=2, split=1), [])
                    self.compact(9, a, [900])
                    self.compact(10, b, [1000, 1001, 1002])
                    self.assertEqual(self.lines.count("ENTER"), self.lines.count("LEAVE"))
                    part = self.lines[:self.lines.index("LEAVE")]
                    prefix = [tuple(map(int, s.split()[1:])) for s in part if s.startswith("PREFIX ")]
                    self.assertEqual([p[0] for p in prefix], [8, 10] * (min(x, y)//2))
                    self.assertTrue(all(n == 1 and w in (1, 2) for _, n, w in prefix))
                    for row, size in ((8, x), (10, y)):
                        self.assertEqual(sum(w for r, _, w in prefix if r == row),
                                         min(size-1, 2*(min(x, y)//2)))
                    self.assertFalse(any(s.startswith(("PP ", "T 9 ", "T 10 ")) for s in part))
                    self.assertIn("GROUP 8 2", self.lines[self.lines.index("LEAVE")+1:])

    def test_split_first_drain(self):
        ids = list(range(20, 41))
        for mode in ("early", "stop-first", "stop-second", "stop", "arrival", "restart"):
            with self.subTest(mode=mode):
                self.simulate(gen(9, ids, 4), gen(10, ids, 3), mode=mode, pair=True, width=2, split=1)
                self.assertEqual(self.lines.count("ENTER"), self.lines.count("LEAVE"))
                if mode in ("early", "stop-first", "stop-second"):
                    part = self.lines[:self.lines.index("LEAVE")]
                    self.assertEqual([s for s in part if s.startswith("PREFIX ")],
                                     ["PREFIX 8 1 2", "PREFIX 10 1 2"])
                for rid in (9, 10):
                    cancelled = mode == "stop-second" if rid == 10 else mode in ("stop", "stop-first")
                    if cancelled:
                        self.assertEqual(self.values("FEED", rid-1), ids[:2])
                        self.assertFalse(self.values("T", rid))
                        self.assertFalse(self.values("PICK", rid-1))
                        self.done(rid, 0, len(ids), "cancel")
                    else:
                        self.compact(rid, ids, list(range(rid*100, rid*100+(4 if rid == 9 else 3))))

    def test_split_fallback_and_errors(self):
        ids = list(range(9, 23))
        for mode in ("fail-first", "fail-second", "fail-finish"):
            self.simulate(gen(9, ids, 3), gen(10, ids, 4), mode=mode, pair=True, width=2, split=1)
            self.assertFalse(any(s.startswith(("T 9 ", "T 10 ", "PP ")) for s in self.lines))
        for flag, width, mode in ((None, 2, "pipe"), ("01", 2, "pipe"), (1, 4, "pipe"), (1, 2, "narrow")):
            self.simulate(gen(9, ids, 3), gen(10, ids, 4), mode=mode, pair=True, width=width, split=flag)
            self.compact(9, ids, [900, 901, 902])
            self.compact(10, ids, [1000, 1001, 1002, 1003])
            self.assertFalse(any(s.startswith("PREFIX 10 ") for s in self.lines))
            if mode != "narrow":
                self.assertIn(f"PREFIX 8 2 {width}", self.lines)

    def test_compact_prefix_progress(self):
        for w in (2, 4):
            for first, second in [(1, 0), (2, 0), (3, 0), (5, 0), (84, 0), (16, 5), (95, 92), (83, 84)]:
                ids = list(range(20, 20 + first))
                more = list(range(140, 140 + second))
                requests = [gen(9, ids, 4)] + ([gen(10, more, 3)] if second else [])
                for batch in (False, True):
                    with self.subTest(w=w, n=first, m=second, batch=batch):
                        self.assertEqual(self.simulate(*requests, batch=batch, pair=True, width=w), [])
                        self.compact(9, ids, [900, 901, 902, 903])
                        if second:
                            self.compact(10, more, [1000, 1001, 1002])
                        prefix = [tuple(map(int, x.split()[1:])) for x in self.lines if x.startswith("PREFIX ")]
                        self.assertEqual(bool(prefix), first > 1)
                        if first > w and (not second or second > w):
                            self.assertEqual(prefix[0], (8, 2 if second else 1, w))

    def test_prefix_drain_cancel_and_guards(self):
        ids = list(range(17, 47))
        for mode in ('stop', 'arrival', 'early', 'second', 'eos'):
            with self.subTest(mode=mode):
                requests = [gen(9, ids, 6)]
                if mode in ('arrival', 'early'):
                    requests.append(gen(10, ids, 4))
                self.simulate(*requests, mode=mode, pair=True, width=4)
                if mode in ('arrival', 'early'):
                    self.compact(10, ids, [1000, 1001, 1002, 1003])
                    self.assertEqual(self.lines.count('POST'), self.lines.count('TAKEN'))
                self.assertEqual(self.lines.count('ENTER'), self.lines.count('LEAVE'))
                if mode == 'stop':
                    self.assertEqual(self.values('FEED', 8), ids[:4])
                    self.assertEqual(self.values('T', 9), [])
                    self.done(9, 0, len(ids), 'cancel')
                else:
                    self.compact(9, ids, [900, 2] if mode == 'eos' else list(range(900, 906)),
                                 'stop' if mode == 'eos' else 'length')
        for w, pair, spec in [(1, True, False), (8, True, False), ('04', True, False),
                              (4, False, False), (2, True, True)]:
            self.simulate(gen(9, ids, 4), pair=pair, spec=spec, width=w)
            self.assertFalse(any(x.startswith('PREFIX ') for x in self.lines))
            self.compact(9, ids, list(range(900, 904)))

    def test_rotate_drain_and_cancel(self):
        for mode in ('early', 'arrival', 'restart', 'stop', 'eos'):
            with self.subTest(mode=mode):
                ids = [13] if mode == 'restart' else [13, 2, 16, 11]
                wait = self.simulate(gen(9, ids, 8), gen(10, [7, 9], 7), mode=mode, pair=True)
                self.assertEqual(len(wait), self.lines.count('POST'))
                if mode == 'restart':
                    self.assertEqual(len(wait), 2)
                self.assertEqual(self.lines.count('ENTER'), self.lines.count('LEAVE'))
                self.compact(10, [7, 9], list(range(1000, 1007)))
                if mode == 'stop':
                    self.assertEqual(self.values('FEED', 8), ids[:2])
                    self.assertEqual(self.values('T', 9), [])
                    self.done(9, 0, len(ids), 'cancel')
                elif mode == 'eos':
                    self.compact(9, ids, [900, 2], 'stop')
                else:
                    self.compact(9, ids, list(range(900, 908)))

    def test_one_token_and_one_prediction(self):
        for mode in ('pipe', 'plain', 'solo'):
            with self.subTest(mode=mode):
                self.assertEqual(self.simulate(gen(9, [2], 1), mode=mode), [])
                self.compact(9, [2], [900])
                if mode == 'solo':
                    self.assertIn('PLAIN 1', self.lines)

    def test_sampled_eos(self):
        self.assertEqual(self.simulate(gen(9, [2, 7, 2], 6), mode='eos'), [])
        self.compact(9, [2, 7, 2], [900, 2], 'stop')

    def test_stop_mid_prompt(self):
        self.assertEqual(self.simulate(gen(9, [13, 2, 4, 5], 5), gen(10, [2, 11, 12], 2),
                                       mode='stop'), [])
        self.assertEqual(self.values('FEED', 8), [13, 2])
        self.assertEqual(self.values('PICK', 8), [])
        self.assertEqual(self.values('T', 9), [])
        self.assertFalse(any(s.startswith('PP 9 ') for s in self.lines))
        self.done(9, 0, 4, 'cancel')
        self.compact(10, [2, 11, 12], [1000, 1001])

    def test_second_arrival_joins_live_compact_row(self):
        # The server tokenizes one request at a time: the second of a burst
        # arrives while the first already decodes in row 8.
        ids = [9, 2, 11, 12]
        for pair in (False, True):
            with self.subTest(pair=pair):
                self.assertEqual(self.simulate(gen(9, ids, 3), mode='second', pair=pair), [])
                self.assertEqual(self.values('ADMITTED'), [1])
                self.compact(9, ids, [900, 901, 902])
                self.compact(10, [32, 33], [1000, 1001])
                start, end = self.lines.index('POST'), self.lines.index('TAKEN')
                self.assertEqual(self.lines[start:end].count('LEAVE'), 1)
                self.assertFalse(any(s.startswith('BEGIN ') for s in self.lines[start:end]))
                self.assertLess(end, self.lines.index('RESET 9'))
                self.assertLess(self.lines.index('RESET 9'), self.lines.index('FEED 8 11'))
                self.assertEqual(self.values('RESET'), [8, 9])

    def test_third_waits_after_two_granted(self):
        # Row 9 has already ended and row 8 is live: the side door stays shut
        # until a full context is released, even with a free extra row.
        ids = [13, 2, 16, 11]
        third = 'GEN 2 rid=11 seed=11 32,33'
        for pair in (False, True):
            with self.subTest(pair=pair):
                self.assertEqual(self.simulate(gen(9, ids, 8), gen(10, [7], 1), mode='third', pair=pair), [third])
                self.compact(9, ids, list(range(900, 908)))
                self.compact(10, [7], [1000])
                self.assertLess(next(i for i, s in enumerate(self.lines) if s.startswith('DONE 10 ')),
                                self.lines.index('POST'))
                self.assertEqual(self.values('RESET'), [8, 9])

    def test_compact_rows_never_draft(self):
        a, b = [2, 34, 30, 2], [15, 2]
        for mode, pair in [('pipe', False), ('pipe', True), ('plain', False), ('solo', False)]:
            with self.subTest(mode=mode, pair=pair):
                self.assertEqual(self.simulate(gen(9, a, 3), gen(10, b, 5), mode=mode, pair=pair, spec=True), [])
                self.compact(9, a, [900, 901, 902])
                self.compact(10, b, [1000, 1001, 1002, 1003, 1004])
                drafts = [i for i, s in enumerate(self.lines) if s.startswith('DRAFT ')]
                if mode == 'solo':
                    self.assertEqual(drafts, [])
                else:
                    # The full contexts draft again once both compact rows wrote their last token (the
                    # DONE lines follow at the end of that round; the mock asserts none is in the step).
                    self.assertTrue(drafts)
                    last = max(i for i, s in enumerate(self.lines) if s.startswith(('T 9 ', 'T 10 ')))
                    self.assertGreater(min(drafts), last)
        # a second compact row arriving while full contexts could draft
        self.assertEqual(self.simulate(gen(9, [9, 2, 11, 12], 3), mode='second', spec=True), [])
        self.compact(10, [32, 33], [1000, 1001])

    def test_arrival_during_eight_way_decode(self):
        self.assertEqual(self.simulate(gen(9, [2, 8], 1), gen(10, [5], 2), mode='initial'), [])
        start, end = self.lines.index('POST'), self.lines.index('RESET 8')
        self.assertEqual(self.lines[start:end].count('LEAVE'), 1)
        self.assertEqual(self.lines[start:end].count('TAKEN'), 2)
        self.assertFalse(any(s.startswith('BEGIN ') for s in self.lines[start:end]))
        self.compact(9, [2, 8], [900])
        self.compact(10, [5], [1000, 1001])

    def test_bounds_and_queue_order(self):
        ids = list(range(95))
        third = gen(11, [17], 1)
        self.assertEqual(self.simulate(gen(9, ids, 32), gen(10, [2], 1), third), [third])
        self.compact(9, ids, list(range(900, 932)))
        self.compact(10, [2], [1000])
        self.assertEqual(self.simulate(gen(9, [2, 3, 4], 2), mode='tiny'), [])
        self.compact(9, [2, 3, 4], [900, 901])
        # pin below 256 (the server's automatic system-prompt pin) changes nothing in an ordinary read either
        for keys in ('pin=1', 'pin=95', 'pin=255'):
            with self.subTest(keys=keys):
                self.assertEqual(self.simulate(gen(9, [11], 1, keys)), [])
                self.compact(9, [11], [900])
        for bad in [gen(9, range(96), 1), gen(9, [2], 33), gen(9, [2], 0), gen(9, [2], -1),
                    gen(9, [4096], 1), gen(9, [-1], 1), gen(1, [9], 1), gen(9, [], 1),
                    gen(9, [11], 1, 'spec=1'), gen(9, [11], 1, 'marks=1'), gen(9, [11], 1, 'pin=256'),
                    gen(9, [11], 1, 'shared=5'), gen(9, [11], 1, 'tail=5')]:
            with self.subTest(line=bad):
                self.assertEqual(self.simulate(bad, third), [bad, third])
                self.assertEqual(self.values('RESET'), [])
                self.assertEqual(self.values('ADMITTED'), [0])

    def test_ordinary_fallback(self):
        line = gen(9, [2, 3, 4], 3)
        for kwargs in [dict(mode='tiny'), dict(mode='near'), dict(mode='disabled'),
                       dict(mode='reset-fail'), dict(cohorts='0'), dict(rounds=2)]:
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.simulate(line, **kwargs), [line])
                self.assertEqual(self.values('ADMITTED'), [0])
                self.assertEqual(self.values('FEED', 8), [])
                self.assertEqual(self.values('T', 9), [])


if __name__ == '__main__':
    unittest.main()
