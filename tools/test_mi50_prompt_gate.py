#!/usr/bin/env python3
"""Stress the prefill pause barrier on Linux or WSL without a GPU.

Run CXX=g++ UBSAN=1 python3 tools/test_mi50_prompt_gate.py or use CXX=clang++.
For a separate ThreadSanitizer run use CXX=g++ TSAN=1 instead.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get('CXX', 'c++')
SOURCE = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50'

# Poll from another translation unit to exercise the inline thread-local hook.
POLL = r'''
#include "ds4_prompt_gate.hpp"
#include <cassert>

void poll_worker(strata::ds4::PromptGate* expected) {
    assert(strata::ds4::active_prompt_gate == expected);
    strata::ds4::prompt_poll();
}
'''

DRIVER = r'''
#include "ds4_prompt_gate.hpp"
#include <cassert>
#include <thread>

using namespace strata::ds4;
void poll_worker(PromptGate*);

// Each stage waits for the previous one, like the hand-off flag waits
// in run_dev_chunks. The producer starts blocked on the controller.
void pipeline() {
    PromptGate gate(4);
    std::atomic<int> active{4}, finished{0}, ready{0}, limit{0};
    std::atomic<bool> decoding{false};
    std::atomic<int> steps[4]{};
    std::thread workers[4];
    for (int d = 0; d < 4; ++d) {
        workers[d] = std::thread([&, d] {
            poll_worker(nullptr);
            active_prompt_gate = &gate;
            ++ready;
            while (d < active) {
                poll_worker(&gate);
                if (d >= active) break;
                if (steps[d] >= (d ? steps[d - 1].load() : limit.load())) {
                    std::this_thread::yield();
                    continue;
                }
                assert(!decoding);
                if ((steps[d] + d) % 17 == 0) std::this_thread::yield();
                ++steps[d];
                assert(!decoding);
            }
            active_prompt_gate = nullptr;
            gate.depart();
            ++finished;
        });
    }
    while (ready != 4) std::this_thread::yield();
    poll_worker(nullptr);
    for (int n = 4; n; --n) {
        for (int round = 0; round < 512; ++round) {
            assert(gate.pause());
            decoding = true;
            int before[4];
            for (int d = 0; d < 4; ++d) before[d] = steps[d];
            limit += 8;
            if (round % 3 == 0) std::this_thread::yield();
            for (int d = 0; d < 4; ++d) assert(steps[d] == before[d]);
            decoding = false;
            gate.resume();
            // Most pauses are back-to-back. Periodically require every
            // remaining stage to make progress through the whole chain.
            if (round % 32 == 31)
                while (steps[n - 1] < limit) std::this_thread::yield();
        }
        active = n - 1;
        // Race a new pause against one worker's departure. Both outcomes
        // are valid on the final round, and only then.
        if (gate.pause()) gate.resume();
        else assert(n == 1);
        while (finished != 5 - n) std::this_thread::yield();
    }
    for (auto& worker : workers) worker.join();
    assert(!gate.pause());
    gate.poll();   // the false return must leave the gate open
}

int main() {
    PromptGate empty(0);
    assert(!empty.pause());
    empty.poll();
    for (int i = 0; i < 8; ++i) pipeline();
    // A worker can leave on an error path before its first poll.
    for (int i = 0; i < 64; ++i) {
        PromptGate gate(1);
        std::thread worker([&] { gate.depart(); });
        assert(!gate.pause());
        worker.join();
        gate.poll();
    }
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class PromptGateTest(unittest.TestCase):
    def test_pause_resume_and_depart(self):
        flags = ['-std=c++17', '-pthread', '-O2', '-I', str(SOURCE)]
        if os.environ.get('TSAN') == '1':
            flags += ['-fsanitize=thread', '-fno-pie', '-no-pie']
        elif os.environ.get('UBSAN') == '1':
            flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
        with tempfile.TemporaryDirectory(prefix='strata-prompt-gate-') as tmp:
            path = Path(tmp)
            (path / 'poll.cpp').write_text(POLL, encoding='utf-8')
            (path / 'driver.cpp').write_text(DRIVER, encoding='utf-8')
            subprocess.run([CXX, *flags, 'driver.cpp', 'poll.cpp', '-o', 'gate'], cwd=tmp, check=True)
            subprocess.run([str(path / 'gate')], cwd=tmp, timeout=30, check=True)


if __name__ == '__main__':
    unittest.main()
