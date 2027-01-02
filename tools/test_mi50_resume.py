#!/usr/bin/env python3
"""Run the MI50 prompt_batch resume path without GPUs (Linux or WSL).

CXX=g++ UBSAN=1 python3 tools/test_mi50_resume.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_resume.py
CXX=g++ TSAN=1 python3 tools/test_mi50_resume.py

Compile the full production method, prefill and decode workers, early row
publication, conversation switching and restore-point bookkeeping. Stand in
for GPU operations with per-stage chunk traces and a deterministic token mapping.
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
        HEADERS.replace('@FENCES@', between('bool flow15 =', 'cudaEvent_t bounds_ready')),
        between('struct Worker {', 'struct Group {'), 'struct Trial {',
        between('    int64_t pos = 0;\n    std::vector<int32_t> toks, ctoks;', '    std::vector<int> sq_base;'),
        between('    void seq_park()', '    void seq_point('),
        '    int short_seq_count() const { return 0; }',
        between('    int seq_count() const {', '    int64_t seq_capacity(int s)'),
        between('    void seq_bind(int s)', '    std::string gpu_reset_err_'),
        between('    Check* mark_room(', '    // checkpoint i of'),
        between('    struct Run {', '        void snaps('), '    };',
        DEVICE_STUBS.replace('@START@', between('if (qstate && run.p0.front()', 'c.n_file = 0;'))
                    .replace('@GATE@', between('if (run.allow_chunk &&', 'if (!chunk_go(k))')),
        between('    void swap_decode_streams()', '\n#endif\n\n    // n tokens at positions'), DRIVER,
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
#include "ds4_fat17.hpp"
using namespace strata::ds4;
#define CK(call) do { if ((call) != cudaSuccess) { err = "stream error"; return false; } } while (0)

struct Chunk {
    @FENCES@
    Fat17Gemm fat17;
    unsigned long long woa_slab17_calls = 0, wob_slab17_calls = 0;
    bool woa_refused17 = false, wob_refused17 = false;
    bool flow = true, borrow = false, lm = false, direct = false, prompt_direct = true;
    int cs = 0;
    int wire = 0, hits = 0, copies = 0, fills = 0, restores = 0;
    bool evict17 = false, reuse_enabled = false;
    uint64_t evictions17 = 0;
    int ring_n = 0, spec_k = -1, n_spec = 0;
    size_t base = 0, n_read = 0, n_dma = 0, n_comp = 0;
    uint64_t it_spec = 0, it_spec_unused = 0;
    std::vector<int> fl_layers;
};
'''

DEVICE_STUBS = r'''
    struct Layer {
        int dev = 0, nm = 1, pv_n = 4, n_slots = 4, prompt_slots = 0;
        struct { int own = -1; int owner(int) const { return own; } } reuse;
    };
    struct Device {
        int id = 0, st = 0, decode_st = 0;
        int xcnt = 0, decode_xcnt = 11, attn_scr = 0, decode_attn = 22;
    };
    std::vector<Layer> L{40};
    std::vector<Device> devs{4};
    std::vector<int> groups = std::vector<int>(4), imgs;
    std::vector<std::unique_ptr<Worker>> workers, prompt_workers;
    int decode_slot_base = 0;
    bool interleave = false, early = false, fill_pipeline = false;
    int wait_rounds[4] = {0, 0, 0, 2};
    bool advance_clock = false;
    std::atomic<int> clock_steps{0};
    std::atomic<bool> fourth_chunk{false};
    int ordered_start = 0;
    std::atomic<int> finished[4]{};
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
    int cudaStreamSynchronize(int& stream) {
        if (expect17) for (int di = 0; di < 4; ++di) {
            if (&stream == &devs[di].st && pending17[di]) {
                if (di == 0 && fail17 == 2) return -1;
                pending17[di] = 0;
            }
        }
        ++stream;
        return cudaSuccess;
    }
    const char* cudaGetErrorString(int) { return "sync failed"; }
    int cudaEventQuery(int) { return cudaSuccess; }
    int ctok(int j, int t) { return j * 1024 + t; }
    int marks_cap() { return 4; }
    int yoco_layer() { return -1; }
    int head_nm() { return 1; }
    bool carry17 = false, fences17 = true;
    int env_tri(const char* key) {
        return std::string(key) == "DS4_PROMPT_CARRY" ? carry17 :
               std::string(key) == "DS4_PROMPT_FENCES" ? fences17 : 0;
    }
    double now_ms() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        // Simulate a slow partner without making this test wait ten seconds.
        if (advance_clock && finished[1] == 15 && decoded == 1) ++clock_steps;
        return std::chrono::duration<double, std::milli>(now).count() + 11000.0 * clock_steps.load();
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
    // DS4_MI50_SIDE17: count restores of borrowed slots and where they ran.
    bool side17 = false;
    int expect17 = 0, fail17 = 0;
    bool skip_last17 = false;
    std::atomic<int> entered17[4]{}, closed17[4]{}, pending17[4]{};
    bool dirty17 = false;
    void assert_clean17() {
        for (int di = 0; di < 4; ++di) {
            assert(!pending17[di] && L[di].reuse.own < 0);
            assert(!devs[di].xcnt && !devs[di].attn_scr && devs[di].decode_st == 100);
        }
        assert(!restored_on_controller);
    }
    std::atomic<bool> side_held{false};
    std::thread::id controller_id;
    std::atomic<int> restored[4]{};
    std::atomic<bool> restored_on_controller{false};
    bool restore_prompt_stage(int di, std::string&) {
        bool owned = false;
        if (expect17 && di == 0 && fail17 == 1 && L[0].reuse.own >= 0) return false;
        for (int il : chunks[di]->fl_layers)
            if (L[il].reuse.own >= 0) {
                owned = true;
                L[il].reuse.own = -1;
            }
        if (owned) {
            ++restored[di];
            if (expect17) pending17[di] = 1;
            if (std::this_thread::get_id() == controller_id) restored_on_controller = true;
        }
        return true;
    }
    bool prepare_decode_streams(std::string&) {
        for (auto& d : devs)
            if (!d.decode_st) d.decode_st = 100;
        return true;
    }
    void check_swapped() {
        for (auto& d : devs) {
            assert(!d.decode_st && d.st >= 100 && d.xcnt == 11 && d.attn_scr == 22);
            assert(!d.decode_xcnt && !d.decode_attn);
        }
    }
    void check_streams() {
        // The real drain must run even on an exception. Only the decode
        // stream should have accumulated synchronization calls.
        for (auto& d : devs) {
            assert(!d.st && !d.xcnt && !d.attn_scr);
            assert(d.decode_st >= 100 + (fill_pipeline ? 1 : std::max(1, decoded.load())));
            assert(d.decode_xcnt == 11 && d.decode_attn == 22);
        }
    }
    void check_ordered() {
        if (expect17) {
            assert_clean17();
            return;
        }
        // All four devices now have work. Preserve FIFO ordering on their
        // prefill streams without a swap or an explicit synchronization.
        for (auto& d : devs) {
            assert(!d.st && !d.xcnt && !d.attn_scr);
            assert(d.decode_st == ordered_start && d.decode_xcnt == 11 && d.decode_attn == 22);
        }
    }
    bool finish_prompt_stage(int di, Run& run, float* row, std::string&) {
        if (!early) return true;
        if (expect17 && run.prompt_seq != 3) {
            // Last chunk restored by the production copy stream.
            L[di].reuse.own = -1;
        }
        const int s = run.prompt_seq;
        // Let the head finish before stage zero. The head's logit row
        // alone cannot establish that the other stages saved their KV.
        if ((s == 1 || s == 2) && di == 0) {
            while (!(finished[s].load() & 8)) {
                prompt_poll();
                if (run.failed->load()) return false;
                std::this_thread::yield();
            }
            const double until = now_ms() + 55;
            do {
                prompt_poll();
                if (run.failed->load()) return false;
                std::this_thread::yield();
            } while (now_ms() < until);
        }
        if (skip_last17 && di == 3 && !s) {
            // Keep the first publication pending while other stages leave.
            while ((!restored[0] || !restored[1] || !restored[2]) && !run.failed->load())
                std::this_thread::yield();
        }
        if (di == 3) row[0] = float(s);
        assert(!(finished[s].fetch_or(1 << di) & (1 << di)));
        return true;
    }
    bool prompt_finish(std::string&) {
        if (expect17 && !fail17) assert_clean17();
        return true;
    }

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
        if (fill_pipeline && decoded == 1) {
            if (!fourth_chunk) return true;
            ordered_start = devs.front().decode_st;
            check_streams();
            check_ordered();
        } else check_swapped();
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
        // The row's reuse decision must not see a gate.
        if (side17) assert(!active_prompt_gate);
        if (dirty17) {
            if (!expect17) assert(active_prompt_gate && !active_prompt_park);
            else {
                assert(active_prompt_park && !pending17[di] && L[di].reuse.own < 0);
                if (active_prompt_gate) {
                    assert(expect17 == 2 && decoded > 0);
                    ++closed17[di];
                } else ++entered17[di];
                c.reuse_enabled = !active_prompt_gate;
            }
        }
        @START@
        const size_t phase = log.size() * items % c.ring_n;
        assert(c.base == phase && c.n_read == phase && c.n_dma == phase && c.n_comp == phase);
        assert(c.it_spec == log.size() * c.n_spec && c.it_spec_unused == log.size());
        for (int k = 0; k < int(run.T.size()); ++k) {
            // As in flow_layer, speculate before deciding whether to dispatch.
            c.spec_k = k;
            c.it_spec += c.n_spec;
            @GATE@
            if (dirty17) {
                assert(active_prompt_gate);
                if (expect17 && c.reuse_enabled) {
                    assert(!pending17[di]);
                    L[di].reuse.own = c.evict17 ? 7 + k : 5;
                }
            }
            if (side17) {
                assert(active_prompt_gate);   // re-armed by allow_chunk
                if (di == 0 && k == 1) {
                    side_held = true;
                    while (!decoded) {
                        prompt_poll();
                        if (run.failed->load()) return false;
                        std::this_thread::yield();
                    }
                }
            }
            // Hold a later prompt in flight until the expected decode turn.
            if (skip_last17 && di == 3 && run.prompt_seq == 3 && !k) {
                while (!decoded && !run.failed->load()) {
                    prompt_poll();
                    std::this_thread::yield();
                }
            }
            if (early && !k && wait_rounds[run.prompt_seq]) {
                assert(active_prompt_gate);
                while (decoded < wait_rounds[run.prompt_seq]) {
                    prompt_poll();
                    if (run.failed->load()) return false;
                    std::this_thread::yield();
                }
                assert(n_logits == 1 && decode_slot_base == 0);
            }
            // Hold the producer inside a layer. Other stages reach the
            // production allow_chunk wait for the next transfer.
            if (interleave && run.prompt_seq == 1 && (fill_pipeline ? k == 2 || k == 3 : !k)) {
                assert(active_prompt_gate);
                at_layer.fetch_or(1 << di);
                if (di == 0 && k == 3) fourth_chunk = true;
                const int target = k == 2 ? 1 : 2;
                while (di == 0 && decoded < target) {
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

    void publish_during_prefill(bool throw_on_publish) {
        early = true;
        ordered_start = 100;
        // The failure case publishes before the pipeline fills. Even then
        // the publication itself must stay on the original compute streams.
        if (throw_on_publish) {
            ids[1].resize(160);
            marks[1][0].first = 112;
        }
        const int length = int(ids[1].size());
        const auto controller = std::this_thread::get_id();
        seq_bind(1);
        std::vector<int> published, consumed;
        std::string err;
        auto publish = [&](int row) {
            assert(std::this_thread::get_id() == controller && !active_prompt_gate);
            check_ordered();
            assert(row == 0 && published.empty());   // final row belongs to the caller
            const int s = 1;
            assert(finished[s] == 15 && batch_logits.at(row * g.vocab) == s);
            assert(sq_bound == 1 && seq_pos(s) == int(ids[s].size()) && seq_tokens(s) == ids[s]);
            published.push_back(row);
            assert(!finished[3] && !decoded);
            assert(ck[1].pos == length - 1 && mk.size() == 1 && mk[0].pos == marks[1][0].first);
            assert(seq_pos(3) == 0 && seq_tokens(3) == ids[3]);
            if (throw_on_publish) throw 1;
        };
        auto decode = [&] {
            assert(std::this_thread::get_id() == controller && !active_prompt_gate);
            check_ordered();
            assert(decode_slot_base == 2 && sq_bound == 1 && !published.empty());
            assert(!finished[3] && decoded < 2 && pos == 3081 + decoded);
            assert(seq_pos(3) == 0 && seq_tokens(3) == ids[3]);
            toks.push_back(90 + decoded);
            ctoks.push_back(ctok(pos, toks.back()));
            ++pos;
            n_logits = 2;
            return ++decoded < 2;
        };
        const bool ok = prompt_batch({1,3}, {ids[1].data(), ids[3].data()}, {length,3200},
                                     {marks[1], marks[3]}, {}, {}, err, {}, &consumed, decode, publish);
        assert(sq_bound == 1 && decode_slot_base == 0 && !published.empty());
        check_ordered();
        for (auto& w : prompt_workers) assert(w->idle());
        if (throw_on_publish) {
            assert(!ok && !err.empty() && gpu_reset_err_ == err && !decoded);
            return;
        }
        assert(ok && err.empty() && (consumed == std::vector<int>{3081,3200}));
        assert(finished[3] == 15 && decoded == 2 && st.tokens == 6281 && ticks == 6281);
        // A second commit of row zero would discard the two decoded tokens,
        // overwrite its checkpoint or double count its prefill work.
        assert(pos == 3083 && toks.size() == 3083 && ctoks.size() == 3083);
        assert(toks[3081] == 90 && toks[3082] == 91 && ctoks[3082] == ctok(3082, 91));
        assert(ck[1].pos == 3080 && mk.size() == 1 && mk[0].pos == 2569);
        seq_bind(3);
        assert(pos == 3200 && toks == ids[3] && ctoks.size() == 3200);
        assert(ck[1].pos == 3199 && mk.size() == 1 && mk[0].pos == 2688);
    }

    void yield_after_publication() {
        early = true;
        ordered_start = 100;
        // All slots are taken. Stage zero has issued row one's first
        // chunk when the controller publishes row zero and frees a slot.
        wait_rounds[1] = 1;
        constexpr int length = 2546;
        std::vector<const int*> data;
        for (int s = 0; s < 4; ++s) {
            ids[s].assign(length, 10 + s);
            marks[s] = {{length - 512, false}};
            data.push_back(ids[s].data());
        }
        std::vector<int> consumed;
        std::string err;
        bool published = false;
        const auto controller = std::this_thread::get_id();
        auto publish = [&](int row) {
            assert(std::this_thread::get_id() == controller && !published && row == 0);
            assert(finished[0] == 15 && sq_bound == 0 && pos == length && toks == ids[0]);
            published = true;
        };
        auto decode = [&] {
            assert(std::this_thread::get_id() == controller && published && !decoded);
            check_ordered();
            toks.push_back(90);
            ctoks.push_back(ctok(pos, 90));
            ++pos;
            ++decoded;
            return false;
        };
        auto yield = [&] { return decoded.load() != 0; };
        assert(prompt_batch({0,1,2,3}, data, std::vector<int>(4, length),
                            std::vector<Marks>(marks, marks + 4), {}, {}, err, yield,
                            &consumed, decode, publish));
        assert(err.empty() && published && decoded == 1 && decode_slot_base == 0);
        assert((consumed == std::vector<int>{length,637,0,0}));
        assert(st.tokens == length + 637 && ticks == st.tokens);
        for (int s = 1; s < 4; ++s) {
            seq_bind(s);
            assert(pos == consumed[s] && toks.size() == size_t(pos) && ctoks.size() == toks.size());
            assert(ck[1].pos == -1 && mk.empty() && !finished[s]);
            for (int j = 0; j < pos; ++j) assert(toks[j] == ids[s][j] && ctoks[j] == ctok(j, toks[j]));
        }
        seq_bind(0);
        assert(pos == length + 1 && toks.size() == size_t(pos) && ctoks.size() == toks.size());
        for (int j = 0; j < length; ++j) assert(toks[j] == ids[0][j] && ctoks[j] == ctok(j, toks[j]));
        assert(ck[1].pos == length - 1 && mk.size() == 1 && mk[0].pos == length - 512);
        early = false;
        expect17 = 0;
        dirty17 = false;
        run({1,2,3}, {length,length,length});
        assert(sq_bound == 0 && pos == length + 1 && toks.back() == 90 && ctoks.back() == ctok(length, 90));
        assert(ck[1].pos == length - 1 && mk.size() == 1 && mk[0].pos == length - 512);
        assert(st.tokens == 4 * length && ticks == st.tokens);
        for (auto& stage : trace)
            for (auto& row : stage) assert((row == std::vector<int>{637,637,637,635}));
    }

    enum PairTest { paired, resumed_leader, resumed_partner, uneven, expired, skipped };
    void publish_interior_rows(PairTest test) {
        early = true;
        advance_clock = test == expired;
        ordered_start = 100;
        wait_rounds[1] = 1;    // The first row never waits for a partner.
        // A nonzero flow cursor on any row disables the interior pair wait.
        const bool combine = test == paired;
        wait_rounds[2] = combine ? 1 : 2;
        wait_rounds[3] = test == skipped ? 2 : wait_rounds[2] + 1;
        const std::vector<int> lengths = dirty17 ? std::vector<int>(4, 2546) :
            std::vector<int>{1024, 1024, 1024, test == uneven ? 1281 : 1024};
        std::vector<const int*> data;
        for (int s = 0; s < 4; ++s) {
            ids[s].assign(lengths[s], 10 + s);
            data.push_back(ids[s].data());
        }
        if (test == resumed_leader || test == resumed_partner) {
            const int s = test == resumed_leader ? 0 : 1;
            // Yield after chunk zero to preserve the production flow cursor.
            early = false;
            marks[s].clear();
            run({s}, {512}, 1);
            early = true;
            seq_bind(0);
        }
        std::vector<int> pending, consumed;
        std::vector<std::vector<int>> rounds;
        std::string err;
        auto publish = [&](int row) {
            check_ordered();
            assert(sq_bound == 0 && row < 3 && finished[row] == 15);
            assert(batch_logits.at(row * g.vocab) == row && seq_tokens(row) == ids[row]);
            assert(seq_pos(row) == lengths[row] && seq_pos(3) == 0);
            pending.push_back(row);
        };
        auto decode = [&] {
            assert(!pending.empty() && sq_bound == 0 && decode_slot_base == 2);
            for (int row : pending) {
                seq_bind(row);
                toks.push_back(90 + row);
                ctoks.push_back(ctok(pos, toks.back()));
                ++pos;
            }
            seq_bind(0);
            rounds.push_back(pending);
            pending.clear();
            ++decoded;
            return false;
        };
        auto stop = [&](int row) { return test == skipped && row == 2; };
        assert(prompt_batch({0,1,2,3}, data, lengths, std::vector<Marks>(4), stop, {}, err, {},
                            &consumed, decode, publish));
        if (combine) assert((rounds == std::vector<std::vector<int>>{{0}, {1,2}}));
        else if (test == skipped) assert((rounds == std::vector<std::vector<int>>{{0}, {1}}));
        else assert((rounds == std::vector<std::vector<int>>{{0}, {1}, {2}}));
        auto expected = lengths;
        if (test == skipped) expected[2] = 0;
        assert(err.empty() && pending.empty() && consumed == expected && sq_bound == 0);
        assert(st.tokens == std::accumulate(expected.begin(), expected.end(), 0) && ticks == st.tokens);
        for (int s = 0; s < 4; ++s) {
            seq_bind(s);
            if (!expected[s]) {
                assert(!pos && toks.empty() && ctoks.empty() && ck[1].pos == -1);
                continue;
            }
            if (s < 3) ids[s].push_back(90 + s);
            assert(pos == int(ids[s].size()) && toks == ids[s] && ctoks.size() == toks.size());
            assert(ctoks.back() == ctok(pos - 1, toks.back()) && ck[1].pos == lengths[s] - 1);
        }
    }

    void configure17(const char* mode, int expected, bool evict = true) {
        setenv("DS4_MI50_BATCH17", mode, 1);
        controller_id = std::this_thread::get_id();
        dirty17 = true;
        expect17 = expected;
        for (int d = 0; d < 4; ++d) {
            chunks[d]->flow15 = true;
            chunks[d]->fl_layers = {d};
            chunks[d]->evict17 = evict;
            L[d].prompt_slots = 1;
        }
    }

    void skipped_final17(int failure) {
        configure17("1", 1);
        skip_last17 = early = true;
        fail17 = failure;
        wait_rounds[3] = 0;
        std::vector<const int*> data;
        for (int s : {0,3,2}) {
            ids[s].assign(2546, 10 + s);
            data.push_back(ids[s].data());
        }
        std::vector<int> consumed;
        std::string err;
        int published = 0;
        const auto publish = [&](int row) {
            assert_clean17();
            assert(row == 0 && !published && !failure);
            ++published;
        };
        const auto decode = [&] {
            assert_clean17();
            assert(published == 1 && decode_slot_base == 2 && !decoded);
            ++decoded;
            return false;
        };
        const bool ok = prompt_batch({0,3,2}, data, std::vector<int>(3,2546), std::vector<Marks>(3),
                                     [](int i){ return i == 2; }, {}, err, {}, &consumed, decode, publish);
        for (auto& w : prompt_workers) assert(w->idle());
        if (failure) {
            assert(!ok && !err.empty() && !decoded && !published);
            return;
        }
        assert(ok && err.empty() && decoded == 1 && published == 1);
        assert((consumed == std::vector<int>{2546,2546,0}));
        assert(!restored_on_controller && restored[0] && restored[1] && restored[2] && restored[3]);
    }

    // A solo row with demand: no pause until asked, then one decode after
    // every stage that borrowed a resident slot restored it on its own
    // worker. Stages without borrowed slots do not restore.
    void side_solo(bool reject) {
        side17 = true;
        controller_id = std::this_thread::get_id();
        for (int d = 0; d < 4; ++d) chunks[d]->fl_layers = {d};
        for (int d : {0, 2}) {
            L[d].prompt_slots = 2;
            L[d].reuse.own = 5;
        }
        seq_bind(0);
        std::vector<int> consumed;
        std::string err;
        int asked = 0;
        auto demand = [&] {
            assert(std::this_thread::get_id() == controller_id);
            ++asked;
            return side_held.load() && !decoded;
        };
        auto decode = [&] {
            assert(std::this_thread::get_id() == controller_id && !active_prompt_gate);
            assert(decode_slot_base == 2 && sq_bound == 0);
            assert(restored[0] == 1 && restored[2] == 1 && !restored[1] && !restored[3]);
            assert(!restored_on_controller);
            for (int d = 0; d < 4; ++d) assert(L[d].reuse.own < 0);
            ++decoded;
            return false;
        };
        auto yield = [&] { return reject && decoded.load() != 0; };
        assert(prompt_batch({1}, {ids[1].data()}, {3081}, {marks[1]}, {}, {}, err, yield, &consumed,
                            decode, {}, demand));
        assert(err.empty() && decoded == 1 && asked >= 1 && decode_slot_base == 0 && sq_bound == 0);
        // One restore per pause. The trailing drain reached every stream.
        assert(restored[0] == 1 && restored[2] == 1 && !restored[1] && !restored[3]);
        for (auto& d : devs) assert(d.decode_st >= 101);   // drained after the decode
        for (int d : {0, 2}) assert(devs[d].st >= 1);          // fenced by their hooks
        for (auto& w : prompt_workers) assert(w->idle());
        assert(consumed == std::vector<int>{reject ? 1234 : 3081});
        assert(seq_pos(1) == consumed[0]);
        // A publish or a batch cannot take the side path.
        assert(!prompt_batch({1,3}, {ids[1].data(), ids[3].data()}, {3081,3200}, {marks[1], marks[3]},
                             {}, {}, err, {}, &consumed, decode, {}, demand));
    }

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
    unsetenv("DS4_MI50_BATCH17");
    for (int mode : {1,2}) {
        Trial t;
        t.configure17(mode == 1 ? "1" : "2", mode, mode == 1);
        t.publish_interior_rows(Trial::paired);
        for (int d = 0; d < 4; ++d) {
            // A reader may still be waiting for row one's first ticket at the pause.
            assert(t.entered17[d] >= 1 && t.entered17[d] + t.closed17[d] == 4);
            assert(mode == 2 ? t.closed17[d] >= 2 : !t.closed17[d]);
            if (t.entered17[d] > 1) assert(t.restored[d]);
            assert(!t.pending17[d]);
        }
    }
    {
        Trial t;
        t.configure17("1", 1);
        t.publish_during_prefill(false);
        for (int d = 0; d < 4; ++d)
            assert(t.devs[d].st >= 2 && t.restored[d] >= 1);
    }
    for (int failure : {0,1,2}) {
        Trial t;
        t.skipped_final17(failure);
    }
    for (int guard = 0; guard < 6; ++guard) {
        Trial t;
        t.configure17(guard == 0 ? "1x" : "1", 0);
        if (guard == 1) t.chunks[1]->flow15 = false;
        if (guard == 2) t.chunks[2]->direct = true;
        if (guard == 3) t.chunks[3]->prompt_direct = false;
        if (guard == 4) t.carry17 = true;
        if (guard == 5) t.fences17 = false;
        t.publish_interior_rows(Trial::paired);
    }
    {
        Trial t;
        t.configure17("1", 1);
        t.yield_after_publication();
    }
    unsetenv("DS4_MI50_BATCH17");
    Chunk c;
    Trial::FlowCursor cursor;
    c.n_comp = 19;
    cursor.save(c);
    cursor.start(c);
    assert(c.n_comp == 0);   // a device with no ring
    for (bool fail : {false, true}) {
        Trial t;
        t.publish_during_prefill(fail);
    }
    for (bool reject : {false, true}) {
        Trial t;
        t.side_solo(reject);
    }
    {
        Trial t;
        t.yield_after_publication();
    }
    for (auto test : {Trial::paired, Trial::resumed_leader, Trial::resumed_partner,
                      Trial::uneven, Trial::expired, Trial::skipped}) {
        Trial t;
        t.publish_interior_rows(test);
    }
    {
        // The same answer makes progress on either side of the transition.
        // Hold stage zero at chunk indices 2 and 3 of a single prompt.
        Trial t;
        t.seq_bind(2);
        t.pos = 1;
        t.toks = {71};
        t.ctoks = {t.ctok(0, 71)};
        t.interleave = t.fill_pipeline = true;
        t.run({1}, {3081});
        assert(t.fourth_chunk && t.decoded == 2 && t.decode_slot_base == 0);
        t.check_ordered();
        for (int n : t.jobs) assert(n == 2);
    }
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
        t.check_streams();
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
        t.check_streams();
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
        flags = ['-std=c++17', '-pthread', '-DSTRATA_USE_HIP', '-I', str(SOURCE)]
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
