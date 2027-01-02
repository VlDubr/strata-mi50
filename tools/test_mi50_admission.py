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
    # Observe the actual pump deadlines without wall-clock timing assertions.
    scheduler = scheduler.replace('eng.pump((int) std::ceil(left))',
                                  r'(std::printf("WAIT %.0f\n", left), eng.pump((int) std::ceil(left)))')
    return '\n'.join([MODEL, *types, SETUP, definition('const auto finish_read ='), SERIAL,
                      state, DECODE, scheduler, definition('const auto on_line ='), DRIVER])


MODEL = r'''
#include "ds4_evt.hpp"
#include <cstring>
#include "ds4_marks.hpp"
#include "ds4_save16.hpp"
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
#include <mutex>
#include <numeric>
#include <sstream>

struct Input {
    std::atomic<bool> stop_all{false};
    std::mutex mu;
    std::vector<long long> stop_rids;
    std::atomic<uint64_t> stop_epoch{0};
    long long cancelled = -1;
    bool stopped(long long rid) const { return stop_all || rid == cancelled; }
    void forget(long long rid) { if (cancelled == rid) cancelled = -1; }
};

int cpipe_k_cfg() { return 0; }

struct Model {
    Input& in;
    std::string mode;
    int slot = 0, logit = -1;
    std::vector<int> rows, slots, empty, parked_history[8];
    std::function<void()> arrive, again;
    bool side() const { return mode.rfind("side", 0) == 0; }
    bool g17() const { return mode.rfind("guest17", 0) == 0; }
    int cursor = 0;
    int paused = -1, paused_slot = -1;
    bool decoding = false;
    int decoded = 0, calls = 0, checked = 0;
    bool sustained() const { return mode.rfind("sustain", 0) == 0; }
    int admission_ms() const {
        if (mode == "save-burst") return 80;
        if (mode == "slow-burst") return 32;
        return mode == "burst" || mode == "small-burst" ? 13 : 0;
    }
    int seq_count() const {
        return mode == "burst" || mode == "slow-burst" || mode == "save-burst" ||
               mode == "pair" || mode == "overflow" || mode == "guest17-burst" || sustained() ? 8 : 3;
    }
    // Admission tests use only the ordinary contexts, including SIDE17 guests.
    int short_seq_count() const { return 0; }
    int short_seq_capacity() const { return 0; }
    bool can_pipe_multi() const { return false; }
    bool can_prefix17() const { return false; }
    int verify_max() const { return seq_count(); }
    int64_t seq_pos(int) const { return pos(); }
    bool reset_short_seq(int, std::string&) { std::abort(); }
    int vocab() const { return 129280; }
    int seq_bound() const { return slot; }
    void seq_bind(int s) { slot = s; }
    const auto& seq_tokens(int s) const { return decoding || mode == "save-burst" ? parked_history[s] : empty; }
    const auto& tokens() const { return seq_tokens(slot); }
    int restorable(int64_t prefix) const { return decoding ? (int) prefix : -1; }
    int dim() const { return 5120; }
    int prompt_chunk() const { return 768; }
    int pipeline_stages() const { return 4; }
    int read_piece_rows() const { return 0; }
    int feed_unit() const { return side() || g17() ? 262144 : 32768; }
    int max_context() const { return feed_unit(); }
    bool marks_inside(int, const std::vector<int64_t>&) const { return true; }
    void begin_request() {}
    void save_profile(bool = true) {}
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
                           const std::function<void(int, int)>& progress, std::string& err,
                           const std::function<bool()>& yield = {}, std::vector<int>* consumed = nullptr,
                           const std::function<bool()>& decode = {},
                           const std::function<void(int)>& publish = {},
                           const std::function<bool()>& demand = {}) {
        assert(!decoding && !seq.empty() && seq.size() == ids.size() && seq.size() == lengths.size());
        if (sustained() && lengths.front() < 96) return false;  // window feed after batch handoff
        assert(seq.size() > 1 || (consumed && (yield || decode)));
        assert(inner.size() == seq.size());
        if (consumed) *consumed = lengths;
        slots = seq;
        rows.clear();
        std::printf("BATCH");
        for (size_t i = 0; i < seq.size(); ++i) {
            assert(!stopped(i));
            if (lengths[i] <= 512) assert(inner[i].empty());
            else {
                if (!side() && !g17() && !sustained() && mode != "overflow" && lengths[i] > prompt_chunk())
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
        if (publish) assert(decode && seq.size() > 1);
        if (demand) assert(g17() && decode && !publish && seq.size() == 1 && slot != seq.front());
        if (g17() && rows.front() == 1) {
            // DS4_MI50_SIDE17 on: stage zero asks yield before each chunk and
            // the controller polls demand. Off: the SIDE16 yield alone.
            assert(seq.size() == 1 && consumed && yield);
            const bool restarting = paused >= 0;
            if (restarting) {
                std::printf("RESUME 1 %d\n", cursor);
                paused = -1;
            }
            const int n = lengths.front(), count = 1 + (n-1)/3072, width = 1 + (n-1)/count;
            for (int k = 0, at = cursor; at < n; ++k, at += width) {
                if (arrive && !restarting && at >= n/4) {
                    progress(0, at);
                    auto post = std::move(arrive);
                    arrive = {};
                    post();
                    std::printf("POST %d\n", at);
                }
                while (demand && demand()) {
                    const int initial = slot;
                    for (bool more = true; more;) {
                        decoding = true;
                        decoded = calls = checked = 0;
                        more = decode();
                        decoding = false;
                        assert(slot == initial && calls == checked);
                        std::printf("STREAM %d %d %d\n", initial, decoded, (int) more);
                    }
                }
                if (demand) assert(!demand());
                const bool stop = yield();
                if (!stop) continue;
                assert(at > cursor);
                paused = rows.front();
                (*consumed)[0] = cursor = at;
                std::printf("YIELD %d\n", at);
                return true;
            }
            std::puts("RETURN");
            return true;
        }
        if (side() && rows.front() == 1) {
            // The first stage checks once before the row and once before
            // each subsequent chunk. Drive the real scheduler callback on
            // the balanced split of the original request, including resumes.
            assert(seq.size() == 1 && consumed && yield && !decode && !publish && slot == seq.front());
            const bool restarting = paused >= 0;
            if (restarting) {
                assert(paused == 1 && paused_slot == slot);
                std::printf("RESUME 1 %d\n", cursor);
                paused = -1;
            }
            const int n = lengths.front(), cap = n >= 32768 ? 3072 : prompt_chunk();
            const int count = 1 + (n-1)/cap, width = 1 + (n-1)/count;
            assert(cursor % width == 0);
            const bool second = restarting || mode == "side-together";
            auto& arrival = second ? again : arrive;
            const int target = second ? (mode == "side" ? 3*n/4 : cursor) : (mode == "side-zero" ? 0 : n/4);
            for (int k = 0, at = cursor; at < n; ++k, at += width) {
                if (arrival && at >= target) {
                    if (at != cursor) progress(0, at);
                    auto post = std::move(arrival);
                    arrival = {};
                    post();
                    std::printf("POST %d\n", at);
                }
                const bool stop = yield();
                std::printf("POLL %d %d %d\n", cursor, k, int(stop));
                if (!stop) continue;
                assert(at > cursor || (mode == "side-zero" && !restarting && k == 0));
                paused = rows.front();
                paused_slot = slot;
                (*consumed)[0] = cursor = at;
                return true;
            }
            std::puts("RETURN");
            return true;
        }
        if (decode) {
            const int initial = slot;
            const bool active = std::find(seq.begin(), seq.end(), initial) == seq.end();
            assert(active || (publish && initial == seq.front()));
            const bool resumed = (mode == "overflow" || sustained()) && paused >= 0;
            if (resumed) {
                assert(rows.front() == paused && initial == paused_slot);
                std::printf("RESUME %d\n", paused);
                paused = -1;
            }
            if ((mode == "overflow" || sustained()) && arrive) {
                auto post = std::move(arrive);
                arrive = {};
                post();
                assert(!yield || !yield());
            }
            // The first stream emits 32 tokens, then 20 four-token turns.
            // The next row publishes at token 112. The first slot frees
            // after turn 24, while the second answer is still in progress.
            const int layers = mode == "sustain-active" ? 70 :
                               sustained() ? (mode == "sustain-edge" ? 26 : 50) :
                               mode == "overflow" && publish ? (int) seq.size() - 1 : 4;
            for (int layer = 0; layer < layers; ++layer) {
                if (sustained()) {
                    const int first = active ? 18 : 0, second = active ? 40 : 21;
                    if (layer == first || layer == second || (mode == "sustain-three" && layer == 23)) {
                        const int row = layer == first ? 0 : layer == second ? 1 : 2;
                        publish(row);
                        assert(slot == initial);
                        std::printf("PUBLISHED %d\n", rows.at(row));
                    }
                } else if (publish && (size_t) layer + 1 < seq.size()) {
                    if (mode == "stop-on-publish") in.cancelled = rows.at(layer);
                    publish(layer);
                    assert(slot == initial);
                    std::printf("PUBLISHED %d\n", rows.at(layer));
                    if ((mode == "pair" && layer == 1) ||
                        (mode == "overflow" && !resumed && lengths.front() <= 4096 && layer > 0 && layer + 1 < layers)) {
                        publish(++layer);
                        assert(slot == initial);
                        std::printf("PUBLISHED %d\n", rows.at(layer));
                    }
                }
                decoding = true;
                decoded = calls = checked = 0;
                const bool more = decode();
                decoding = false;
                assert(slot == initial && calls == checked && (decoded || !more));
                std::printf("STREAM %d %d %d\n", initial, decoded, (int) more);
                if (!more && (!publish || (size_t) layer + 2 >= seq.size())) break;
            }
            if (mode == "error-after-publish") { err = "batch failure"; return false; }
        } else assert(slot == seq.front());
        if (arrive) {
            assert(!yield || !yield());
            auto post = std::move(arrive);
            arrive = {};
            post();
            if (yield && yield()) {
                assert(consumed && lengths.front() > 768);
                paused = rows.front();
                paused_slot = seq.front();
                consumed->assign(seq.size(), 0);
                const int chunks = (lengths.front() + prompt_chunk() - 1) / prompt_chunk();
                (*consumed)[0] = (lengths.front() + chunks - 1) / chunks;
                progress(0, consumed->front());
                if (mode == "stop-on-yield") in.cancelled = paused;
                return true;
            }
        }
        for (size_t i = 0; i < seq.size(); ++i)
            if (rows[i] == paused) {
                assert(seq[i] == paused_slot && lengths[i] == 8442 + paused);
                std::printf("RESUME %d\n", paused);
                paused = -1;
            }
        for (size_t i = 0; i < seq.size(); ++i)
            if (!stopped(i)) progress(i, lengths[i] / 2);
        if (mode == "overflow" || sustained()) std::puts("RETURN");
        return true;
    }
    bool select_prompt_row(int row, std::string& err) {
        assert(slots.at(row) == slot && !in.stopped(rows.at(row)));
        assert(rows.at(row) != paused);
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
    constexpr int slot_max = 4;
    strata::ds4::save16::Spill spill;
    constexpr size_t slot_min = 1024;
    // Only admission advances this clock. Engine::pump still times out when idle.
    double clock_ms = 0;
    const auto now_ms = [&] { return clock_ms; };
    const auto io_read_bytes = [] { return 0; };
    const auto settle_start = [] {};
    const auto settle_stop = [] {};
    // A cancelled read can also check the device before the first round.
    const auto check_gpu_clean = [&] { if (m.decoding && m.calls) ++m.checked; };
    const auto inject_fatal_now = [] { return false; };
    const auto gpu_fatal_text = [](const std::string&) { return false; };
    const auto die_gpu_fatal = [](const std::string&) { std::abort(); };
    const auto reset_or_die = [&] { std::printf("RESET %d\n", m.slot); };
    const auto prompt_begin = [&](Req& r, bool geni, const std::string&, Prompt& p) {
        if (m.decoding) {
            assert((m.mode == "overflow" || m.sustained() || m.g17()) && !geni && r.ids.size() < 96 &&
                   !in.stopped(r.rid));
            std::printf("INSERT %lld %d\n", r.rid, m.slot);
        }
        p.t0 = now_ms();
        clock_ms += m.admission_ms();
        if (geni) p.pics.emplace_back();
        if (r.tail > 0) p.cuts.push_back({r.tail, false});
        if (r.shared > 0) p.cuts.push_back({r.shared, true});
        if (m.mode == "reuse" && r.rid == 1) p.from = p.done = 64;
        if (m.mode == "cache" && r.rid == 1) {
            p.from = p.done = r.ids.size() - 1;
            p.cuts.clear();
        }
        return true;
    };
    const auto prompt_end = [](Prompt&) {};
'''

SERIAL = r'''
    const auto prompt_piece = [&](Req& r, const std::string& tag, auto stopped, Prompt& p, size_t n, auto) {
        if (stopped()) return finish_read(r, tag, p, false, true, "");
        if (m.sustained() || m.g17()) {
            const size_t left = r.ids.size() - p.done;
            const size_t take = std::min(n, left);
            assert(take && (!m.decoding || take == (left <= 17 ? left : 16)));
            std::printf("WINDOW %lld %zu %zu\n", r.rid, p.done, take);
            if (take < left) {
                p.done += take;
                if (m.mode == "sustain-stop") in.cancelled = r.rid;
                return true;
            }
        }
        assert(n >= r.ids.size() - p.done);
        std::printf("SERIAL %lld\n", r.rid);
        p.done = r.ids.size();
        p.next_cut = p.cuts.size();
        m.logit = r.ids.front();
        return true;
    };
'''

DECODE = r'''
    const auto round_turn = [&](bool during_prefill = false, int* remaining = nullptr) {
        assert(m.decoding == during_prefill);
        if (during_prefill) ++m.calls;
        int extra = 0;
        if (remaining) {
            assert(during_prefill && m.calls == 1 && *remaining > 0);
            const auto fresh = std::count_if(acts.begin(), acts.end(), [](const auto& a) {
                return !a->reading && !a->produced;
            });
            if (m.sustained()) {
                const auto active = std::count_if(acts.begin(), acts.end(), [](const auto& a) {
                    return !a->reading && !a->done;
                });
                assert(active >= 2 && active <= 3 && fresh <= 1 && *remaining == 3);
            } else assert(fresh == 2 || (fresh == 3 && m.mode == "overflow"));
            // Simulate a ring drain before the shared budget is exhausted.
            extra = std::min(*remaining, 5);
            for (const auto& a : acts)
                if (!a->reading) extra = std::min(extra, (int) (a->limit - a->produced - 1));
            std::printf("RING %d %d\n", *remaining, extra);
            *remaining -= extra;
        }
        for (int step = 0; step <= extra; ++step) {
            if (during_prefill) ++m.decoded;
            for (auto& a : acts) if (!a->reading) {
                assert(!a->done);
                if (during_prefill) bind(a->seq);
                assert(a->tok == a->r.rid && a->counter == a->produced + 1);
                assert(a->P.done == a->r.ids.size() && a->P.next_cut == a->P.cuts.size());
                std::printf("T %lld %d\n", a->r.rid, a->tok);
                ++busy_n;
                ++a->produced;
                a->done = a->produced == a->limit;
                if (!a->done) ++a->counter;
            }
        }
    };
'''

DRIVER = r'''
    const auto posted = [&](const std::string& line) {
        ++lines_posted;
        if (short_line(line)) ++short_posted;
    };
    std::vector<std::string> during;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.rfind("STOP ", 0) == 0) { in.cancelled = std::stoll(line.substr(5)); continue; }
        if (line == "first-token") {
            assert(eng.pump(0) && eng.pump(0));
            assert(acts.size() == 1 && acts.front()->produced == 1);
            continue;
        }
        if (line.rfind("history ", 0) == 0) {
            std::istringstream fields(line.substr(8));
            int seq, count, token;
            assert(fields >> seq >> count >> token);
            assert(seq >= 0 && seq < m.seq_count() && count >= 0);
            m.parked_history[seq].assign(count, token);
            continue;
        }
        if (line == "idle") {
            while (eng.pump(0)) {}
            assert(acts.empty());
            continue;
        }
        if (line.rfind("again ", 0) == 0) {
            assert(m.side() && !m.again);
            m.again = [&, next = line.substr(6)] {
                posted(next);
                eng.add([&, next] { on_line(next); }, kLine);
            };
            continue;
        }
        if (line.rfind("during ", 0) == 0) {
            during.push_back(line.substr(7));
            m.arrive = [&] {
                for (const auto& next : during) {
                    posted(next);
                    eng.add([&, next] { on_line(next); }, kLine);
                }
            };
            continue;
        }
        posted(line.rfind("late ", 0) == 0 ? line.substr(5) : line);
        if (m.admission_ms() && lines_taken == 1) {
            // The second arrival runs inside the first turn's pump.
            // Queue the remaining lines after the second admission.
            eng.add([&, line] {
                on_line(line);
                std::string next;
                while (std::getline(std::cin, next)) {
                    posted(next);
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
    assert(!m.arrive && !m.again && short_posted.load() == short_taken);
    assert(acts.empty() && read_line.empty() && waiting.empty());
    // A priority QUIT can stop the engine ahead of a previously queued turn.
    assert(!turn_queued || (quit && eng.stopped()));
    assert(std::all_of(seq_rid.begin(), seq_rid.end(), [](auto id) { return id == -1; }));
}
'''


def gen(rid, *, short=False, shared=False, image=False, size=None, tokens=1):
    n = size or (16 if short else 8442 + rid)
    meta = 'shared=128' if shared else f'tail={n - 512}'
    command = 'GENI' if image else 'GEN'
    file = ' pic' if image else ''
    return f'{command} {tokens} rid={rid} {meta}{file} ' + ','.join([str(rid)] * n)


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class AdmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix='strata-admission-')
        cls.addClassCleanup(temp.cleanup)
        cls.binary = Path(temp.name) / 'admission'
        flags = ['-fsanitize=undefined', '-fno-sanitize-recover=all'] if os.environ.get('UBSAN') == '1' else []
        subprocess.run([CXX, '-std=c++17', '-pthread', '-I', str(SOURCE), *flags,
                        '-x', 'c++', '-', '-o', str(cls.binary)], input=harness(), text=True, check=True)

    def check_run(self, lines, *, batches=(), serial=(), cancel=(), errors=(), resets=(),
                  mode='ok', enabled=True, window=5, short_rounds=None, stream_rounds=None, settings=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith(('DS4_', 'STRATA_DS4_'))}
        env.update(STRATA_DS4_PROMPT_BATCH=str(int(enabled)), STRATA_DS4_PROMPT_BATCH_MS=str(window))
        if short_rounds is not None:
            env['STRATA_DS4_SHORT_ROUNDS'] = str(short_rounds)
        if stream_rounds is not None:
            env['STRATA_DS4_STREAM_ROUNDS'] = str(stream_rounds)
        env.update(settings or {})
        result = subprocess.run([str(self.binary), mode], input='\n'.join(lines) + '\n', text=True,
                                capture_output=True, timeout=5, env=env, cwd=self.binary.parent)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        def rows(label):
            return [line.split()[1:] for line in result.stdout.splitlines() if line.startswith(label + ' ')]

        self.assertEqual([tuple(map(int, row)) for row in rows('BATCH')], list(batches))
        self.assertEqual([int(row[0]) for row in rows('SERIAL')], list(serial))
        self.assertEqual([int(row[0]) for row in rows('RESET')], list(resets))
        self.assertEqual([int(row[0]) for row in rows('ERR')], list(errors))
        expected = [(int(x.split('rid=')[1].split()[0]), int(x.split(' rid=')[0].split()[-1]))
                    for x in lines if 'rid=' in x]
        self.assertCountEqual([(int(r[0]), int(r[1]), r[5]) for r in rows('DONE')],
                              [(rid, 0, 'cancel') if rid in cancel else (rid, count, 'length')
                               for rid, count in expected])
        lengths = {int(x.split('rid=')[1].split()[0]): x.split()[-1].count(',') + 1
                   for x in lines if 'rid=' in x}
        for batch in batches:
            for rid in batch:
                if rid not in cancel and rid not in serial:
                    self.assertIn([str(rid), str(lengths[rid]), str(lengths[rid])], [r[:3] for r in rows('PP')])
        return result.stdout.splitlines()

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
            for stream in (0, 4):
                events = self.check_run(lines, mode='burst', window=0, stream_rounds=stream,
                                        serial=(1,), batches=[tuple(range(2, 9))])
                self.assertFalse(any(x.startswith('WAIT ') for x in events))
        with self.subTest(command='QUIT'):
            self.check_run(lines[:4] + ['QUIT'], mode='burst', window=50,
                           cancel=(1, 2, 3, 4), resets=(0, 1, 2, 3))

    def test_long_burst_deadlines(self):
        long = [gen(i) for i in range(1, 9)]
        # The first long input waits only the original window. A second
        # one allows up to one window per pump, even if a fourth has not
        # arrived yet. At 32 ms per row the 200 ms cap leaves just 8 ms
        # after row six. Pending row eight is still taken without a wait.
        for mode, lines, stream, window, expected in (
                ('burst', long[:3], 4, 50, [37, 50, 50]),
                ('burst', long, 4, 50, [37] + [50] * 6),
                ('slow-burst', long, 4, 50, [18, 50, 50, 50, 40, 8]),
                ('burst', long, 4, 240, [227, 224, 211, 198, 185, 172, 159]),
                ('burst', long, 0, 50, [37, 24, 11]),
                ('small-burst', long[:2], 4, 50, [37, 24]),
                ('burst', [gen(1, size=160)] + long[1:], 4, 50, [37, 24, 11]),
                ('burst', long[:2] + [gen(3, size=160)] + long[3:], 4, 50, [37, 50, 11])):
            with self.subTest(mode=mode, n=len(lines), stream=stream, window=window, expected=expected):
                events = self.check_run(lines, mode=mode, window=window, stream_rounds=stream,
                                        batches=[tuple(range(1, len(lines) + 1))])
                self.assertEqual([int(x.split()[1]) for x in events if x.startswith('WAIT ')], expected)

    def test_burst_excludes_solo_and_active_answer(self):
        events = self.check_run([gen(1)], mode='burst', window=50, stream_rounds=4, serial=(1,))
        self.assertEqual([x for x in events if x.startswith('WAIT ')], ['WAIT 37'])
        events = self.check_run([gen(1, short=True, tokens=10), gen(2), gen(3)],
                                mode='burst', window=50, stream_rounds=4, serial=(1,), batches=[(2, 3)])
        self.assertFalse(any(x.startswith('WAIT ') for x in events))

    def test_slow_save_leaves_time_for_the_next_long_arrival(self):
        # All slots contain a previous conversation. Each save consumes
        # 80 ms, but the entire burst must still stop waiting at 200 ms.
        history = [f'history {i} 2048 100' for i in range(8)]
        lines = [gen(i) for i in range(1, 9)]
        events = self.check_run(history + lines, mode='save-burst', window=50, stream_rounds=4,
                                batches=[tuple(range(1, 9))])
        self.assertEqual([x for x in events if x.startswith('WAIT ')], ['WAIT 50', 'WAIT 40'])
        for n in (160, 2547):
            events = self.check_run(history + [gen(1, size=n)], mode='save-burst', window=50, stream_rounds=4,
                                    serial=(1,))
            self.assertEqual([x for x in events if x.startswith('WAIT ')], ['WAIT 50'] if n > 768 else [])

    def test_mixed(self):
        for first, mode in [(gen(1, short=True), 'ok'), (gen(1, shared=True), 'ok'),
                            (gen(1, image=True), 'ok'), (gen(1), 'reuse')]:
            with self.subTest(first=first[:40], mode=mode):
                self.check_run([first, gen(2), gen(3)], mode=mode, batches=[(2, 3)], serial=(1,))

    def test_short_turns_before_long(self):
        lines = [gen(1), gen(2, size=160, tokens=4), gen(3, size=256, tokens=4)]
        events = self.check_run(lines, short_rounds=16, batches=[(2, 3), (1,)])
        before = events[:events.index('BATCH 1')]
        for rid in (2, 3):
            self.assertEqual(before.count(f'T {rid} {rid}'), 4)
        # No split when the long prompt fits in a chunk or priority is off.
        self.check_run([gen(1, size=768), gen(2, size=160)], short_rounds=16, batches=[(1, 2)])
        self.check_run(lines, short_rounds=0, batches=[(1, 2, 3)])

    def test_cached_and_tiny_after_idle(self):
        # A previous stream must not spend the new stream's budget.
        for mode, prompt in [('cache', gen(1, tokens=4)), ('ok', gen(1, short=True, tokens=4))]:
            with self.subTest(mode=mode):
                events = self.check_run([gen(9, short=True, tokens=21), 'idle', gen(2), prompt],
                                        mode=mode, short_rounds=16, serial=(9, 1), batches=[(2,)])
                self.assertEqual(events[:events.index('BATCH 2')].count('T 1 1'), 4)

    def test_short_turn_budget(self):
        # A large output requested from a small prompt must not starve the long read.
        for requested, budget in [(1, 1), (16, 16), (32, 32), (64, 64), (100, 64)]:
            with self.subTest(requested=requested):
                events = self.check_run([gen(1), gen(2, short=True, tokens=budget + 7)],
                                        short_rounds=requested, serial=(2,), batches=[(1,)])
                self.assertEqual(events[:events.index('BATCH 1')].count('T 2 2'), budget)
                self.assertEqual(events.count('T 2 2'), budget + 7)

    def test_short_turns_do_not_renew(self):
        # Two queued requests acquire the slots released by the short
        # group. The deferred read must be included in this second batch.
        lines = [gen(1)] + [gen(i, size=160) for i in range(2, 6)]
        self.check_run(lines, short_rounds=16, batches=[(2, 3), (1, 4, 5)])

    def test_stream_answers_during_single_read(self):
        # The first answer finishes before the second. Its slot stays
        # bound across callbacks and is reusable once the batch returns.
        lines = [gen(1), gen(2, short=True, tokens=2), gen(3, short=True, tokens=6), gen(4, short=True)]
        events = self.check_run(lines, stream_rounds=2, batches=[(1,)], serial=(2, 3, 4))
        self.assertEqual([x for x in events if x.startswith('STREAM ')],
                         ['STREAM 1 2 1', 'STREAM 1 2 1', 'STREAM 1 1 0'])
        first_done = next(i for i, x in enumerate(events) if x.startswith('DONE 2 '))
        self.assertLess(events.index('BATCH 1'), first_done)
        self.assertLess(first_done, events.index('STREAM 1 2 1'))
        self.assertLess(events.index('STREAM 1 1 0'), events.index('SERIAL 4'))
        self.assertLess(events.index('SERIAL 4'), events.index('T 1 1'))

    def test_stream_round_limit_and_disabled(self):
        lines = [gen(1), gen(2), gen(3, short=True, tokens=70)]
        for requested, expected in [(None, 0), (0, 0), (1, 1), (100, 16)]:
            with self.subTest(stream_rounds=requested):
                events = self.check_run(lines, stream_rounds=requested, short_rounds=1,
                                        serial=(3,), batches=[(1, 2)])
                streams = [x for x in events if x.startswith('STREAM ')]
                self.assertEqual(streams, [f'STREAM 2 {expected} 1'] * (4 if expected else 0))
                self.assertEqual(events.count('T 3 3'), 70)
        self.check_run([gen(1), gen(2, short=True, tokens=3)], serial=(2, 1))
        self.check_run(lines, stream_rounds=2, enabled=False, serial=(1, 2, 3))

    def test_publish_before_last_prompt(self):
        events = self.check_run([gen(1), gen(2), gen(3), gen(4, short=True)],
                                batches=[(1, 2, 3)], serial=(4,), stream_rounds=2)
        self.assertEqual([x for x in events if x.startswith('PUBLISHED ')], ['PUBLISHED 1', 'PUBLISHED 2'])
        self.assertLess(events.index('T 1 1'), events.index('PUBLISHED 2'))
        self.assertLess(events.index('T 2 2'), events.index('SERIAL 4'))
        self.assertEqual(events.count('STREAM 0 1 0'), 2)
        for rid in (1, 2):
            self.assertEqual(sum(x.startswith(f'PP {rid} ') for x in events), 1)
        for size in (767, 768):
            events = self.check_run([gen(1, size=160), gen(2, size=size)], batches=[(1, 2)], stream_rounds=1)
            self.assertEqual('PUBLISHED 1' in events, size == 768)

    def test_publish_during_active_stream(self):
        events = self.check_run([gen(1), gen(2), gen(3, short=True, tokens=9)], stream_rounds=2, short_rounds=5,
                                batches=[(1, 2)], serial=(3,))
        first = events.index('PUBLISHED 1')
        turn = events.index('STREAM 2 2 1')
        self.assertIn('T 1 1', events[first:turn])
        self.assertEqual(events[first:turn].count('T 3 3'), 2)
        self.assertLess(turn, events.index('T 2 2'))

    def test_initial_publish_budget(self):
        events = self.check_run([gen(1, tokens=32), gen(2)], batches=[(1, 2)],
                                stream_rounds=4, short_rounds=32)
        self.assertIn('STREAM 0 32 0', events)
        self.assertLess(events.index('STREAM 0 32 0'), events.index('T 2 2'))
        # A longer reply gets the same first turn. Another row becomes
        # ready before the second turn and must not extend the budget.
        events = self.check_run([gen(1, tokens=70), gen(2, tokens=8), gen(3)], batches=[(1, 2, 3)],
                                stream_rounds=4, short_rounds=32)
        self.assertEqual([x for x in events if x.startswith('STREAM ')],
                         ['STREAM 0 32 1'] + ['STREAM 0 4 1'] * 3)
        events = self.check_run([gen(1, tokens=8), gen(2)], batches=[(1, 2)],
                                stream_rounds=4, short_rounds=1)
        self.assertEqual([x for x in events if x.startswith('STREAM ')], ['STREAM 0 4 1', 'STREAM 0 4 0'])

    def test_joint_publish_budget(self):
        for short, expected in [(0, 4), (12, 24), (32, 64), (64, 64)]:
            with self.subTest(short=short):
                events = self.check_run([gen(1), gen(2, tokens=70), gen(3, tokens=70), gen(4)],
                                        mode='pair', batches=[(1, 2, 3, 4)],
                                        stream_rounds=4, short_rounds=short)
                start = events.index('PUBLISHED 3')
                end = events.index(f'STREAM 0 {expected} 1', start)
                self.assertEqual([x for x in events if x.startswith('RING ')],
                                 [f'RING {expected-1} {min(expected-1, 5)}'])
                for rid in (2, 3):
                    self.assertEqual(events[start:end].count(f'T {rid} {rid}'), expected)
                    self.assertEqual(events.count(f'T {rid} {rid}'), 70)
        events = self.check_run([gen(i, tokens=80) for i in range(1, 5)], mode='pair',
                                batches=[(1, 2, 3, 4)], stream_rounds=4, short_rounds=32)
        self.assertEqual([x for x in events if x.startswith('STREAM ')],
                         ['STREAM 0 32 1', 'STREAM 0 4 1', 'STREAM 0 4 1'])
        self.assertFalse(any(x.startswith('RING ') for x in events))
        events = self.check_run([gen(i) for i in range(1, 5)], mode='pair',
                                batches=[(1, 2, 3, 4)], stream_rounds=1, short_rounds=0)
        self.assertFalse(any(x.startswith('RING ') for x in events))

    def test_publish_cancel_and_error(self):
        pair = [gen(1), gen(2)]
        for mode, failed in [('stop-on-publish', ()), ('bad-row', (1,))]:
            events = self.check_run(pair, mode=mode, stream_rounds=1, batches=[(1, 2)],
                                    cancel=(1,), errors=failed, resets=(0,))
            self.assertNotIn('T 1 1', events)
            self.assertIn('STREAM 0 0 0', events)
        self.check_run(pair, mode='error-after-publish', stream_rounds=1, batches=[(1, 2)],
                       cancel=(2,), errors=(2,), resets=(1,))

    def test_fill_released_slots_during_two_fresh_turns(self):
        long = [gen(i, size=2545, tokens=32) for i in range(1, 9)]
        short = [gen(i, size=n, tokens=32) for i, n in [(9, 25), (10, 95), (11, 16)]]
        # A GEN can be in waiting already, in the reader queue when the
        # leader publishes, or behind seven long lines after a leader yield.
        for scenario, lines in [
                ('posted', long + ['during ' + x for x in short]),
                ('waiting', long + short),
                ('resumed', long[:1] + ['during ' + x for x in long[1:] + short])]:
            with self.subTest(scenario=scenario):
                resumed = scenario == 'resumed'
                batches = ([(1,)] if resumed else []) + [tuple(range(1, 9))]
                events = self.check_run(lines, mode='overflow', batches=batches, serial=(9, 10, 11),
                                        stream_rounds=4, short_rounds=32)
                self.assertEqual('RESUME 1' in events, resumed)
                self.assertEqual([x.split()[1] for x in events if x.startswith('INSERT ')], ['9', '10'])
                self.assertIn('INSERT 9 0', events)  # only the leader's slot is free
                # With a resumed leader, each single row gets just its own
                # 32 rounds. Only the two turns with a guest use the ring.
                width = 1 if resumed else 2
                self.assertEqual([x for x in events if x.startswith('STREAM ')],
                                 ['STREAM 0 32 0'] * (7 if resumed else 4))
                self.assertEqual([x for x in events if x.startswith('RING ')],
                                 ['RING 31 5'] * 2 if resumed else ['RING 63 5'] * 3)
                for rid, first in [(9, 2), (10, 2 + width)]:
                    start = events.index(f'PUBLISHED {first + width - 1}')
                    end = events.index(f'PUBLISHED {first + width}')
                    self.assertLess(start, events.index(f'SERIAL {rid}'))
                    self.assertLess(events.index(f'SERIAL {rid}'), events.index(f'T {first} {first}'))
                    for member in [*range(first, first + width), rid]:
                        self.assertEqual(events[start:end].count(f'T {member} {member}'), 32)
                self.assertLess(events.index('RETURN'), events.index('SERIAL 11'))

    def test_fresh_unpaired_rows_keep_their_own_turn(self):
        # A fresh prompt beyond the pair threshold publishes singly too.
        # The resumed-leader shortcut must not apply on this path.
        lines = [gen(i, size=4097, tokens=32) for i in range(1, 9)]
        events = self.check_run(lines + ['during ' + gen(9, size=25, tokens=32)], mode='overflow',
                                batches=[tuple(range(1, 9))], serial=(9,), stream_rounds=4, short_rounds=32)
        self.assertFalse(any(x.startswith(('INSERT ', 'RING ')) for x in events))
        self.assertLess(events.index('RETURN'), events.index('SERIAL 9'))

    def test_resumed_single_checks_both_output_limits(self):
        # Row 1 releases a slot. Row 2 needs one more token than the
        # initial budget, so a guest must wait for an ongoing-stream turn.
        lines = [gen(1, size=2545, tokens=32)]
        lines += ['during ' + gen(i, size=2545, tokens=33 if i == 2 else 1) for i in range(2, 9)]
        for limit in (1, 33):
            with self.subTest(limit=limit):
                events = self.check_run(lines + ['during ' + gen(9, short=True, tokens=limit)], mode='overflow',
                                        batches=[(1,), tuple(range(1, 9))], serial=(9,), stream_rounds=4, short_rounds=32)
                self.assertIn('RESUME 1', events)
                row3 = events.index('PUBLISHED 3')
                self.assertEqual(events[:row3].count('T 2 2'), 32)
                self.assertNotIn('INSERT 9 0', events[:row3])
                if limit == 1:
                    self.assertLess(row3, events.index('INSERT 9 0'))
                    self.assertLess(events.index('T 9 9'), events.index('PUBLISHED 4'))
                else:
                    self.assertLess(events.index('RETURN'), events.index('SERIAL 9'))

    def test_overflow_short_waves_cannot_renew_priority_over_a_waiting_long_read(self):
        # Two full snapshots arrive while all eight slots are in use.
        # Only 9 may join a pair. The long request at 10 blocks 11..24.
        lines = [gen(i, size=2545, tokens=32) for i in range(1, 9)]
        lines += ['during ' + gen(i, size=2545 if i == 10 else 25, tokens=32) for i in range(9, 25)]
        events = self.check_run(lines, mode='overflow', batches=[tuple(range(1, 9)), (10,)],
                                serial=[9, *range(11, 25)], short_rounds=32, stream_rounds=4)
        self.assertEqual([x for x in events if x.startswith('INSERT ')], ['INSERT 9 0'])
        self.assertLess(events.index('RETURN'), events.index('SERIAL 11'))

        # The last original answer gets all its turns alongside 11..16.
        # The next wave occupies the freed slots but cannot get another
        # 32 rounds before the queued long prompt starts.
        read = events.index('BATCH 10')
        self.assertEqual(events[:read].count('T 8 8'), 32)
        self.assertLess(events.index('SERIAL 17'), read)
        for rid in range(17, 24):
            self.assertLess(read, events.index(f'T {rid} {rid}'))
        self.assertLess(events.index('T 10 10'), events.index('SERIAL 24'))

    def test_parked_slot_prefers_reuse_then_avoids_a_save_then_uses_lru(self):
        long = [gen(i, size=2545, tokens=32) for i in range(1, 9)]
        late = ['during ' + gen(i, size=25, tokens=32) for i in (9, 10)]
        # After guest 9, slots 1, 2 and 0 have been released in that order.
        # Give the free slots controlled histories while the workers are parked.
        for lengths, match, expected in [((1023, 1024, 1025), None, 0),  # avoid a save
                                         ((1023, 1024, 0), None, 2),     # empty
                                         ((1024, 1024, 1024), None, 1),  # LRU tie
                                         ((1023, 1024, 0), 1, 1)]:       # reusable prefix
            with self.subTest(lengths=lengths, match=match):
                history = [f'history {i} {n} {10 if i == match else 0}' for i, n in enumerate(lengths)]
                events = self.check_run(history + long + late, mode='overflow', batches=[tuple(range(1, 9))],
                                        serial=(9, 10), short_rounds=32, stream_rounds=4)
                self.assertEqual([x for x in events if x.startswith('INSERT ')],
                                 ['INSERT 9 0', f'INSERT 10 {expected}'])

    def test_parked_read_preserves_fifo_and_window_path(self):
        long = [gen(i, size=2545, tokens=8) for i in range(1, 9)]
        # A flow read would re-enter the held model mutex. Do not start
        # one or bypass the queue head to process an eligible follower.
        for head, settings in [
                (gen(9, short=True, tokens=9), {}),
                (gen(9, short=True, image=True), {}),
                (gen(9, short=True), {'DS4_PICK': 'adaptive'}),
                (gen(9, size=96), {}),
                (gen(9, size=25), {'DS4_PICK_MIN': '25'}),
                (gen(9, size=96), {'DS4_PICK_MIN': '128'})]:
            with self.subTest(head=head[:36], settings=settings):
                flow = head.split()[-1].count(',') + 1 >= int(settings.get('DS4_PICK_MIN', '96'))
                events = self.check_run(long + ['during ' + head, 'during ' + gen(10, short=True)],
                                        mode='overflow', short_rounds=8, stream_rounds=4, settings=settings,
                                        batches=[tuple(range(1, 9))] + ([(9,)] if flow else []),
                                        serial=(10,) if flow else (9, 10))
                self.assertFalse(any(x.startswith('INSERT ') for x in events))
                self.assertLess(events.index('RETURN'), events.index('SERIAL 10'))

    def test_parked_read_skips_stopped_head(self):
        long = [gen(i, size=2545, tokens=8) for i in range(1, 9)]
        for resumed in (False, True):
            with self.subTest(resumed=resumed):
                lines = long[:1] + ['during ' + x for x in long[1:]] if resumed else long
                batches = ([(1,)] if resumed else []) + [tuple(range(1, 9))]
                events = self.check_run(lines + ['during ' + gen(9, short=True), 'STOP 9'], mode='overflow',
                                        batches=batches, short_rounds=8, stream_rounds=4, cancel=(9,), resets=(0,))
                self.assertNotIn('T 9 9', events)
                self.assertFalse(any(x.startswith('INSERT ') for x in events))

    def test_parked_read_needs_room_and_a_fresh_pair(self):
        for replies, budget in [(40, 8), (1, 0), (1, 8)]:
            with self.subTest(replies=replies, budget=budget):
                lines = [gen(i, size=2545, tokens=replies) for i in range(1, 9)]
                events = self.check_run(lines + ['during ' + gen(9, short=True, tokens=1)],
                                        mode='overflow', batches=[tuple(range(1, 9))], serial=(9,),
                                        stream_rounds=4, short_rounds=budget)
                self.assertEqual(events.count('T 9 9'), 1)
                if replies <= budget:
                    self.assertLess(events.index('PUBLISHED 3'), events.index('T 9 9'))
                    self.assertLess(events.index('T 9 9'), events.index('PUBLISHED 4'))
                else:
                    self.assertLess(events.index('RETURN'), events.index('SERIAL 9'))

    def test_sustained_overflow_one_window_per_pause(self):
        long = [gen(i, size=1202, tokens=128) for i in range(1, 9)]
        for mode, size, resumed in [('sustain', 25, False), ('sustain-three', 33, False), ('sustain', 25, True)]:
            with self.subTest(mode=mode, resumed=resumed):
                short = [gen(i, size=n, tokens=32) for i, n in [(9, size), (10, 95), (11, 25)]]
                split = 1 if resumed else 8
                lines = long[:split] + ['during ' + x for x in long[split:] + short]
                batches = ([(1,)] if resumed else []) + [tuple(range(1, 9))]
                events = self.check_run(lines, mode=mode, batches=batches,
                                        serial=(9, 10, 11), short_rounds=32, stream_rounds=4)
                self.assertEqual('RESUME 1' in events, resumed)
                end = events.index('RETURN')
                self.assertEqual([x for x in events[:end] if x.startswith('INSERT ')],
                                 ['INSERT 9 0', 'INSERT 10 0'])
                self.assertEqual([x for x in events[:end] if x.startswith('WINDOW ')],
                                 ['WINDOW 9 0 16', f'WINDOW 9 16 {size-16}'] +
                                 [f'WINDOW 10 {i} 16' for i in range(0, 80, 16)] + ['WINDOW 10 80 15'])
                self.assertEqual([x for x in events[:end] if x.startswith('STREAM ')],
                                 ['STREAM 0 32 1'] + ['STREAM 0 4 1'] * 49)
                self.assertEqual(events[:end].count('T 1 1'), 128)
                self.assertEqual(events[:end].count('T 2 2'), (50 - 21) * 4)
                self.assertLess(events.index('T 2 2'), events.index('INSERT 9 0'))
                self.assertLess(events.index('INSERT 9 0'), events.index('INSERT 10 0'))
                self.assertLess(end, events.index('SERIAL 11'))
                for rid in (9, 10):
                    self.assertEqual(events[:end].count(f'T {rid} {rid}'), 32)
                    window = events.index(f'WINDOW {rid} 0 16')
                    self.assertEqual(events[window:events.index(f'SERIAL {rid}')].count('T 2 2'),
                                     (1 if rid == 9 else 5) * 4)
                    self.assertIn('RING 3 3', events[events.index(f'SERIAL {rid}'):events.index(f'T {rid} {rid}')])

    def test_sustained_answer_and_seven_reads_fill_the_pipeline(self):
        lines = [gen(1, size=1202, tokens=192), 'first-token']
        lines += [gen(i, size=1202, tokens=256) for i in range(2, 9)]
        lines += ['during ' + gen(i, size=25, tokens=32) for i in (9, 10)]
        events = self.check_run(lines, mode='sustain-active', window=0, short_rounds=32, stream_rounds=4,
                                batches=[(1,), tuple(range(2, 9))], serial=(9, 10))
        start = events.index('BATCH 2 3 4 5 6 7 8')
        end = events.index('RETURN', start)
        done = next(i for i, x in enumerate(events) if x.startswith('DONE 1 '))
        self.assertLess(events.index('T 1 1'), start)
        self.assertLess(events.index('T 3 3'), done)
        self.assertEqual([x for x in events[done:end] if x.startswith('INSERT ')],
                         ['INSERT 9 0', 'INSERT 10 0'])
        for rid in (9, 10):
            self.assertEqual(events[done:end].count(f'T {rid} {rid}'), 32)
        # Both published reads keep all four tokens per callback.
        for rid, published in [(2, 18), (3, 40)]:
            self.assertEqual(events[start:end].count(f'T {rid} {rid}'), (70 - published) * 4)

    def test_sustained_window_stop_and_batch_handoff(self):
        lines = [gen(i, size=1202, tokens=128) for i in range(1, 9)] + ['during ' + gen(9, size=25, tokens=32)]
        for mode in ('sustain-stop', 'sustain-edge'):
            with self.subTest(mode=mode):
                stop = mode == 'sustain-stop'
                events = self.check_run(lines, mode=mode, batches=[tuple(range(1, 9))],
                                        serial=() if stop else (9,), cancel=(9,) if stop else (),
                                        resets=(0,) if stop else (), short_rounds=32, stream_rounds=4)
                end = events.index('RETURN')
                self.assertEqual(events[:end].count('WINDOW 9 0 16'), 1)
                self.assertNotIn('T 9 9', events[:end])
                if stop:
                    self.assertNotIn('T 9 9', events)
                else:
                    self.assertEqual(events[end:].count('WINDOW 9 16 9'), 1)
                    self.assertEqual(events[end:].count('T 9 9'), 32)

    def test_stream_while_resuming_or_cancelling_a_read(self):
        events = self.check_run([gen(1), 'during ' + gen(2, short=True, tokens=5)],
                                short_rounds=1, stream_rounds=2, serial=(2,), batches=[(1,), (1,)])
        self.assertEqual(events[:events.index('RESUME 1')].count('T 2 2'), 5)
        self.assertIn('STREAM 1 2 0', events)
        events = self.check_run([gen(1), gen(2, short=True, tokens=4)], mode='stop',
                                stream_rounds=2, serial=(2,), batches=[(1,)], cancel=(1,), resets=(0,))
        self.assertLess(events.index('STREAM 1 1 0'), events.index('RESET 0'))
        self.assertNotIn('T 1 1', events)

    def test_short_arrives_during_read(self):
        # Simulate the reader posting a short line while the GPU pipeline
        # has already consumed part of a long prompt with a tail checkpoint.
        for long in [(1,), (1, 2)]:
            with self.subTest(long=long):
                lines = [gen(i) for i in long] + ['during ' + gen(3, short=True, tokens=4)]
                events = self.check_run(lines, short_rounds=16, serial=(3,), batches=[long, long])
                self.assertIn('PP 1 768 8443', [' '.join(x.split()[:4]) for x in events])
                self.assertEqual(events[:events.index('RESUME 1')].count('T 3 3'), 4)
                self.assertEqual(events.count('T 1 1'), 1)

    def test_second_short_during_solo_prefill(self):
        # Two independent arrivals at 25% and 75% of the 128K cold run.
        # The old policy leaves the second line waiting for all 43 chunks.
        lines = [gen(1, size=131072), 'during ' + gen(2, size=23, tokens=2),
                 'again ' + gen(3, size=22, tokens=2)]
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                events = self.check_run(lines, mode='side', window=0, short_rounds=32, stream_rounds=4,
                                        settings={'STRATA_DS4_SIDE16': '1'} if enabled else {},
                                        batches=[(1,)] * (3 if enabled else 2), serial=(2, 3))
                self.assertEqual([x for x in events if x.startswith('POST ')], ['POST 33539', 'POST 100617'])
                self.assertEqual(events[:events.index('RESUME 1 33539')].count('T 2 2'), 2)
                self.assertEqual(events[:events.index('RETURN')].count('T 3 3'), 2 if enabled else 0)
                self.assertEqual(events.count('RESUME 1 100617'), int(enabled))
                self.assertEqual(events.count('T 1 1'), 1)

    def test_repeated_yield_requires_four_more_chunks(self):
        # A second group already posted on restart must not starve the
        # large read. Exercise both immediate and chunk-eligible guests.
        for size in (22, 96, 256):
            with self.subTest(size=size):
                lines = [gen(1, size=131072), 'during ' + gen(2, size=23, tokens=2),
                         'again ' + gen(3, size=size, tokens=32)]
                events = self.check_run(lines, mode='side-early', window=0, short_rounds=32, stream_rounds=4,
                                        settings={'STRATA_DS4_SIDE16': '1'}, batches=[(1,)]*3, serial=(2, 3))
                self.assertEqual([x for x in events if x.startswith('POLL 33539 ')],
                                 [f'POLL 33539 {k} {int(k == 4)}' for k in range(5)])
                self.assertEqual(events[:events.index('RESUME 1 45735')].count('T 3 3'), 32)
                self.assertEqual(events.count('T 1 1'), 1)

    def test_repeated_yield_limits(self):
        for length, size, rearm in ((32767, 22, False), (32768, 22, True), (131072, 257, False)):
            with self.subTest(length=length, size=size):
                lines = [gen(1, size=length), 'during ' + gen(2, size=23, tokens=2),
                         'again ' + gen(3, size=size, tokens=2)]
                events = self.check_run(lines, mode='side-early', window=0, short_rounds=32, stream_rounds=4,
                                        settings={'STRATA_DS4_SIDE16': '1'}, serial=(2, 3),
                                        batches=[(1,)] * (3 if rearm else 2))
                self.assertEqual(events[:events.index('RETURN')].count('T 3 3'), 2 if rearm else 0)

    def test_short_before_first_chunk_rearms_after_progress(self):
        for mode, prefix, runs in [('side-zero', 'during ', 3), ('side-together', '', 2)]:
            with self.subTest(mode=mode):
                lines = [gen(1, size=131072), prefix + gen(2, size=23, tokens=2),
                         'again ' + gen(3, size=96, tokens=2)]
                events = self.check_run(lines, mode=mode, window=0, short_rounds=32, stream_rounds=4,
                                        settings={'STRATA_DS4_SIDE16': '1'}, serial=(2, 3), batches=[(1,)]*runs)
                self.assertEqual(events.count('RESUME 1 0'), int(mode == 'side-zero'))
                start = events.index('POST 0', events.index('T 2 2'))
                self.assertEqual(events[start+1:start+6], [f'POLL 0 {k} {int(k == 4)}' for k in range(5)])
                self.assertEqual(events[:events.index('RESUME 1 12196')].count('T 3 3'), 2)

    def test_repeated_yield_waits_for_previous_answer(self):
        # A long reply still has one token left on restart. The next
        # arrival must not renew its priority budget.
        lines = [gen(1, size=131072), 'during ' + gen(2, size=23, tokens=33),
                 'again ' + gen(3, size=22, tokens=2)]
        events = self.check_run(lines, mode='side-early', window=0, short_rounds=32, stream_rounds=0,
                                settings={'STRATA_DS4_SIDE16': '1'}, serial=(2, 3), batches=[(1,), (1,)])
        before = events[:events.index('RETURN')]
        self.assertEqual(before.count('T 2 2'), 32)
        self.assertNotIn('T 3 3', before)

    def test_side17_guest_during_solo_prefill(self):
        # DS4_MI50_SIDE17: the 23-token question is answered while the
        # workers are parked. The 128K read neither drains nor restarts.
        side = {'DS4_MI50_SIDE17': '1'}
        lines = [gen(1, size=131072), 'during ' + gen(2, size=23, tokens=2)]
        events = self.check_run(lines, mode='guest17', window=0, short_rounds=32, settings=side,
                                batches=[(1,)], serial=(2,))
        end = events.index('RETURN')
        self.assertIn('POST 33539', events)
        self.assertEqual([x for x in events if x.startswith('INSERT ')], ['INSERT 2 1'])
        self.assertEqual([x for x in events[:end] if x.startswith('WINDOW ')], ['WINDOW 2 0 16', 'WINDOW 2 16 7'])
        self.assertEqual([x for x in events if x.startswith('STREAM ')], ['STREAM 1 2 0'])
        self.assertEqual(events[:end].count('T 2 2'), 2)
        self.assertLess(next(i for i, x in enumerate(events) if x.startswith('DONE 2 ')), end)
        self.assertFalse(any(x.startswith(('YIELD ', 'RESUME ')) for x in events))
        # Two questions together: one pause, one guest at a time.
        lines.append('during ' + gen(3, size=22, tokens=2))
        events = self.check_run(lines, mode='guest17', window=0, short_rounds=32, settings=side,
                                batches=[(1,)], serial=(2, 3))
        end = events.index('RETURN')
        self.assertEqual([x for x in events if x.startswith('STREAM ')], ['STREAM 1 4 0'])
        for rid in (2, 3):
            self.assertEqual(events[:end].count(f'T {rid} {rid}'), 2)

    def test_side17_staged_backlog(self):
        # A saturated queue of tiny questions fits in one pause. Larger
        # windows must be served in bounded pauses, without a full drain.
        for size, count, pauses in [(26, 8, 1), (64, 8, 3), (26, 11, 2)]:
            with self.subTest(size=size, count=count):
                ids = tuple(range(2, 2 + count))
                lines = [gen(1, size=65536)] + ['during ' + gen(i, size=size, tokens=2) for i in ids]
                events = self.check_run(lines, mode='guest17-burst', window=0, short_rounds=32,
                                        settings={'DS4_MI50_SIDE17': '1'}, batches=[(1,)], serial=ids)
                end = events.index('RETURN')
                self.assertEqual(len([s for s in events[:end] if s.startswith('STREAM ')]), pauses)
                self.assertFalse(any(s.startswith(('YIELD ', 'RESUME ')) for s in events))
                for rid in ids:
                    self.assertEqual(events[:end].count(f'T {rid} {rid}'), 2)

    def test_side17_fallbacks(self):
        # A reply over the short budget falls back to the SIDE16 drain at
        # stage zero's next check. Adaptive picks and the default keep SIDE16 only.
        side = {'DS4_MI50_SIDE17': '1'}
        for tokens, settings, at in [(40, side, 33539), (2, {**side, 'DS4_PICK': 'adaptive'}, 33539),
                                     (2, {}, 33539)]:
            with self.subTest(tokens=tokens, settings=settings):
                lines = [gen(1, size=131072), 'during ' + gen(2, size=23, tokens=tokens)]
                events = self.check_run(lines, mode='guest17', window=0, short_rounds=32, settings=settings,
                                        batches=[(1,), (1,)], serial=(2,))
                self.assertFalse(any(x.startswith('INSERT ') for x in events))
                # SIDE17 parks once, serves nobody and hands over to the yield.
                self.assertEqual([x for x in events if x.startswith('STREAM ')],
                                 ['STREAM 1 0 0'] if tokens == 40 else [])
                self.assertIn(f'YIELD {at}', events)
                resume = events.index(f'RESUME 1 {at}')
                self.assertEqual(events[:resume].count('T 2 2'), min(tokens, 32))
                self.assertEqual(events.count('T 2 2'), tokens)

    def test_yield_hint_and_slot_limits(self):
        for size in (96, 256):
            events = self.check_run([gen(1), 'during ' + gen(2, size=size)], short_rounds=16,
                                    serial=(2,), batches=[(1,), (1,)])
            self.assertLess(events.index('T 2 2'), events.index('RESUME 1'))
        # Neither an over-threshold prompt nor a short one without a free
        # slot should interrupt the read in progress.
        self.check_run([gen(1), 'during ' + gen(2, size=257)], short_rounds=16,
                       serial=(2,), batches=[(1,)])
        self.check_run([gen(1), gen(2), gen(3), 'during ' + gen(4, short=True)], short_rounds=16,
                       serial=(4,), batches=[(1, 2, 3)])

    def test_quit_waiting_long(self):
        self.check_run([gen(1), 'late QUIT'], short_rounds=16, cancel=(1,), resets=(0,))
        self.check_run([gen(1), 'during ' + gen(2, size=160), 'during QUIT'], short_rounds=16,
                       batches=[(1,)], cancel=(1, 2), resets=(0, 1))

    def test_stop_on_yield(self):
        events = self.check_run([gen(1), 'during ' + gen(2, size=160)], short_rounds=16,
                                mode='stop-on-yield', batches=[(1,)], serial=(2,), cancel=(1,), resets=(0,))
        self.assertNotIn('RESUME 1', events)
        self.assertEqual(events.count('T 2 2'), 1)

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
    decision = batch[batch.index('bool yielded = false;'):batch.index('std::vector<Run> runs(nr);')]
    init = batch[batch.index('dispatch[i].store(0)'):batch.index('r.prompt_seq =')]
    worker = batch[batch.index('[&, di] {', batch.index('stages[di]->submit(')):]
    worker = worker[:worker.index('});') + 1]
    halt = src[src.index('bool halt_end(int di,'):]
    halt = halt[:halt.index('\n    }') + len('\n    }')]
    gate = src[src.index('if (run.allow_chunk &&'):]
    gate = gate[:gate.index('if (!chunk_go(k))')]
    settle = batch[batch.index('const auto settle_stage ='):batch.index('std::vector<std::function<void()>> park')]
    return (DISPATCH.replace('@HALT@', halt).replace('@DECISION@', decision).replace('@INIT@', init)
            .replace('@GATE@', gate).replace('@WORKER@', worker).replace('@SETTLE@', settle))


DISPATCH = r'''
#include "ds4_prompt_gate.hpp"
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>
using namespace strata::ds4;

struct Run {
    int prompt_seq = -1, handoff_base = -1;
    std::vector<unsigned> seq;
    std::vector<int64_t> p0, snap_pos;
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
    struct Device { int id = 0, computes = 0, *st = &computes; };
    std::array<Device, 4> devs{};
    Chunk& fit(Chunk& c, size_t i) { assert(i == 1); return c; }
    void cudaSetDevice(int) {}
    void cudaStreamSynchronize(int* count) { ++*count; }
    const char* kHalted = "stopped";
    @HALT@

    void exercise(int stop_at, bool error, bool pause = false, bool at_mark = false) {
        // Complete two chunks, cancel inside a five-chunk row, skip an
        // entire row, then reuse the unissued tickets for the final row.
        constexpr size_t nr = 4;
        constexpr unsigned base = 100;
        Run runs[nr];
        struct Cursor { int saved = 0; void save(const Chunk&) { ++saved; } };
        struct { Cursor prompt_flow[4]; } sqs[nr];
        std::atomic<int> dispatch[nr];
        std::atomic<bool> failed{false};
        std::string errors[4];
        std::vector<float> batch_logits(nr);
        struct { int vocab = 1; } g;
        int taken[4][nr]{}, restored[4]{}, per_stage[4]{};
        std::atomic<int> finished[nr]{};
        const bool publish = pause;
        std::function<bool(int)> stopped;
        std::function<bool()> yield;
        const bool decode = pause;
        PromptGate gate(4);
        std::vector<std::function<void()>> park;
        if (pause) yield = [&] { return taken[0][0] == 2 && taken[0][1] >= stop_at; };
        else stopped = [&](int i) { return i == 2 || (i == 1 && taken[0][1] == stop_at); };
        @DECISION@
        for (size_t i = 0; i < nr; ++i) {
            Run& r = runs[i];
            r.prompt_seq = (int) i;
            r.seq.resize(i == 1 ? 5 : 2);
            for (size_t k = 0; k < r.seq.size(); ++k) r.p0.push_back((i == 1 ? 512 : 0) + k * 512);
            r.snap_pos.push_back(at_mark && i == 1 ? r.p0[stop_at] : r.p0.back() + 511);
            @INIT@
        }
        const auto run_dev_chunks = [&](int di, Run& run, std::string& err) {
            const size_t i = &run - runs;
            auto* qstate = &sqs[i];
            Chunk& c = storage[di];
            if (i == 3) assert(restored[di] == 1);
            for (int k = 0; k < (int) run.seq.size(); ++k) {
                @GATE@
                ++taken[di][i];
            }
            return true;
        };
        #define CK(call) (void)(call)
        @SETTLE@
        #undef CK
        const auto restore_prompt_stage = [&](int di, std::string& err) {
            assert(sqs[1].prompt_flow[di].saved == 1);
            assert(err.empty() && storage[di].left == 0);
            assert(storage[di].copies == 1 && devs[di].computes == 1);
            ++restored[di];
            if (error) err = "restore failed";
            return !error;
        };
        const auto finish_prompt_stage = [&](int di, Run&, float*, std::string&) {
            ++per_stage[di];
            return true;
        };
        for (size_t di = 0; di < 4; ++di) {
            // Run stage zero to completion first so every downstream
            // stage sees the cancellation before it reads the first ticket.
            auto work = @WORKER@;
            work();
            assert(!active_prompt_gate);
        }
        if (pause) {
            assert(!gate.pause());
            // End before the requested chunk, or finish the row if the
            // checkpoint in scratch would otherwise be lost.
            assert(yielded && !failed && dispatch[0] == 2);
            assert(dispatch[1] == (at_mark ? 5 : -stop_at - 1));
            assert(dispatch[2] == -1 && dispatch[3] == -1);
            assert(finished[0] == 4 && finished[1] == (at_mark ? 4 : 0));
            assert(!finished[2] && !finished[3]);
            for (int d = 0; d < 4; ++d) {
                assert(taken[d][0] == 2 && taken[d][1] == (at_mark ? 5 : stop_at));
                assert(!taken[d][2] && !taken[d][3] && errors[d].empty());
                assert(restored[d] == (stop_at > 0 && !at_mark) && per_stage[d] == (at_mark ? 2 : 1));
            }
            return;
        }
        assert(dispatch[1] == -stop_at - 1);
        if (error) {
            assert(failed && errors[0] == "restore failed" && dispatch[3] == 0);
            assert(!runs[3].allow_chunk(1, 1));  // a waiting reader must exit
            return;
        }
        assert(!failed && dispatch[0] == 2 && dispatch[2] == -1 && dispatch[3] == 2);
        assert(pipeline_full);
        assert(runs[3].handoff_base == 2 + stop_at);
        assert(runs[3].seq.front() == base + 3 + stop_at);
        for (int d = 0; d < 4; ++d) {
            assert(taken[d][0] == 2 && taken[d][1] == stop_at && !taken[d][2] && taken[d][3] == 2);
            assert(restored[d] == 1 && per_stage[d] == 2 && errors[d].empty());
        }
    }
};

int main() {
    for (int n = 1; n < 5; ++n) Pipeline{}.exercise(n, false);
    Pipeline{}.exercise(2, true);
    for (int n = 0; n < 5; ++n) Pipeline{}.exercise(n, false, true);
    Pipeline{}.exercise(2, false, true, true);
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class DispatchTest(unittest.TestCase):
    def test_cancel_drain_and_reuse(self):
        with tempfile.TemporaryDirectory(prefix='strata-dispatch-') as tmp:
            binary = Path(tmp) / 'dispatch'
            subprocess.run([CXX, '-std=c++17', '-pthread', '-I', str(SOURCE), '-x', 'c++', '-', '-o', str(binary)],
                           input=dispatch_harness(), text=True, check=True)
            subprocess.run([str(binary)], cwd=tmp, timeout=5, check=True)


GATE = r'''
#include "ds4_prompt_gate.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <thread>
#include <vector>
using namespace strata::ds4;

int main() {
    // The hook runs on each parking worker, once per pause, and finishes
    // before pause() returns. Workers without a hook park as before.
    PromptGate gate(3);
    std::atomic<int> hooks{0}, wrong{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    for (int w = 0; w < 3; ++w)
        threads.emplace_back([&, w] {
            const auto self = std::this_thread::get_id();
            const std::function<void()> hook = [&, self] {
                if (std::this_thread::get_id() != self) ++wrong;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                ++hooks;
            };
            active_prompt_gate = &gate;
            if (w < 2) active_prompt_park = &hook;
            while (!stop.load()) {
                prompt_poll();
                std::this_thread::yield();
            }
            active_prompt_gate = nullptr;
            active_prompt_park = nullptr;
            gate.depart();
        });
    for (int round = 1; round <= 3; ++round) {
        assert(gate.pause());
        assert(hooks.load() == 2 * round);
        gate.resume();
        // A worker still parked from the last pause counts for the next one
        // without its hook: it has issued nothing since. Let them leave.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    stop = true;
    for (auto& t : threads) t.join();
    assert(!gate.pause() && !wrong.load() && hooks.load() == 6);
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class GateTest(unittest.TestCase):
    def test_park_hook(self):
        with tempfile.TemporaryDirectory(prefix='strata-gate-') as tmp:
            binary = Path(tmp) / 'gate'
            subprocess.run([CXX, '-std=c++17', '-pthread', '-I', str(SOURCE), '-x', 'c++', '-', '-o', str(binary)],
                           input=GATE, text=True, check=True)
            subprocess.run([str(binary)], cwd=tmp, timeout=5, check=True)


if __name__ == '__main__':
    unittest.main()
