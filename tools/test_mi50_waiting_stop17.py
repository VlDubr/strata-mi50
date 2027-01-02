#!/usr/bin/env python3
"""Replay queued MI50 STOP handling on the host without an engine process.

CXX=g++ UBSAN=1 python3 -B tools/test_mi50_waiting_stop17.py
CXX=clang++ UBSAN=1 python3 -B tools/test_mi50_waiting_stop17.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get("CXX", "c++")
SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50/ds4_main.cpp"


def harness():
    source = SRC.read_text(encoding="utf-8")

    def part(first, last, *, after=""):
        start = source.index(first, source.index(after))
        return source[start:source.index(last, start) + len(last)]

    # Run the real parser and the reader's STOP branch, but inject lines
    # directly rather than spinning up the detached stdin thread.
    parse_ids = part("std::vector<int> parse_ids(", "\n}")
    req = part("struct Req {", "\n};")
    parse_gen = part("bool parse_gen(", "\n}").replace("bool parse_gen(", "bool parse_real(")
    lines = source[source.index("struct Lines {"):source.index("    void forget(")]
    lines += part("    void forget(", "\n    }")
    stop = part('if (l == "STOP") stop_all.store(true);', "\n                    }")
    pending = part("uint64_t retired_epoch17 =", "\n        };")
    retire = part("const auto retire_waiting17 =", "\n        };")
    admit_waiting = part("const auto admit_waiting =", "\n        };")
    on_line = part("const auto on_line =", "\n        };")
    retry = part("if (best < 0) {", "\n            }", after="const auto admit = [&](const std::string& ln")
    entry = part("if (k_cfg != 0 && K >= 2", ") {")
    continuation = part("bool cont = !draining && lines_posted.", ";")

    return r"""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
""" + parse_ids + "\n" + req + "\n" + parse_gen + "\n" + lines + r"""
    void post(const std::string& l) {
        std::lock_guard<std::mutex> lk(mu);
""" + stop + r"""
    }
};

int main() {
    Lines in;
    bool short17 = true, quit = false, staging_lines = false;
    int short_live = 0;
    long long follow_at17 = -1, busy_n = 0;
    auto admit_short = [](bool) { std::abort(); };
    long long lines_taken = 0, short_taken = 0;
    std::deque<std::string> waiting;
    std::vector<long long> seq_rid{40, 41, 42, 43, 44, 45, 46, 47};
    auto post = [&](long long rid) { in.post("STOP " + std::to_string(rid)); };
    int parsed = 0;
    long long inject = -1;
    auto parse_gen = [&](const std::string& ln, Req& r, bool geni) {
        ++parsed;
        if (inject >= 0) {
            // Post after the snapshot, before cancellation is acknowledged.
            // Joining here catches holding the input lock across parsing.
            std::thread sender([&] { post(inject); });
            sender.join();
            inject = -1;
        }
        return parse_real(ln, r, geni);
    };
""" + pending + "\n" + retire + r"""
    auto admit = [&](const std::string& ln) {
        // Only model the slot claim. No GPU or KV state is involved.
        auto slot = std::find(seq_rid.begin(), seq_rid.end(), -1LL);
        assert(slot != seq_rid.end());
        Req r;
        assert(parse_real(ln, r, ln.rfind("GENI ", 0) == 0));
        *slot = r.rid;
    };
""" + admit_waiting + r"""
    auto pipe = [&](bool during_prefill, bool draining = false) {
        std::atomic<long long> lines_posted{lines_taken};
""" + continuation + r"""
        struct Model { bool can_pipe_multi() const { return true; } } m;
        const int k_cfg = 2, K = 2, nn = 8;
        const bool all_in_need = true;
        const std::deque<int> read_line;
        bool can_enter = false;
""" + entry + r"""
            can_enter = true;
        }
        if (!draining) assert(can_enter == cont);
        return cont;
    };
    auto short_line = [](const std::string&) { return false; };
    auto settle_stop = [] {};
    auto settle = [&] { if (!waiting.empty()) admit_waiting(); };
""" + on_line + r"""
    // --pack can submit more GEN lines than available conversations.
    on_line("GEN 512 rid=1 1,2,3");
    on_line("GEN 32 rid=2 3,4");
    on_line("GENI 32 rid=3 pic 4,5,6,7");
    on_line("GEN 32 rid=4 3,4");
    for (int i = 0; i < 1000; ++i) settle();
    assert(parsed == 0 && waiting.size() == 4 && pipe(false));
    post(2);
    post(2);
    assert(!pipe(false) && pipe(true) && !pipe(true, true));
    inject = 3;
    settle();
    assert(waiting.size() == 3 && parsed == 1 && !pipe(false) && !in.stopped(2));
    settle();
    assert(waiting.size() == 2 && parsed == 2 && pipe(false) && !in.stopped(3));
    assert(waiting[0] == "GEN 512 rid=1 1,2,3" && waiting[1] == "GEN 32 rid=4 3,4");

    // A STOP can be visible before the engine event for its own GEN.
    post(42);
    post(5);
    settle();
    assert(in.stopped(42) && in.stopped(5) && parsed == 2);
    on_line("GEN 24 temperature=0 rid=5 8,9,10");
    assert(waiting.size() == 2 && parsed == 3 && !in.stopped(5));
    for (int i = 0; i < 1000; ++i) settle();
    assert(parsed == 3 && in.stopped(42));

    // The feature gate and global shutdown leave the ordinary path alone.
    post(4);
    short17 = false;
    settle();
    assert(pipe(false) && waiting.size() == 2 && parsed == 3);
    short17 = true;
    quit = true;
    settle();
    assert(waiting.size() == 2 && parsed == 3);
    quit = false;
    in.post("STOP");
    settle();
    assert(waiting.size() == 2 && parsed == 3);
    in.stop_all.store(false);

    // A full slot becomes available during a short answer. Cancellation
    // must proceed, but ordinary admission must wait for the last short row.
    short_live = 2;
    seq_rid[0] = -1;
    settle();
    assert(waiting.size() == 1 && parsed == 4 && !in.stopped(4));
    assert(in.stopped(42) && !in.stopped(1) && seq_rid[0] == -1);
    short_live = 1;
    settle();
    assert(seq_rid[0] == -1);
    short_live = 0;
    settle();
    assert(seq_rid[0] == 1 && seq_rid[2] == 42 && waiting.empty());

    // A stale STOP matches the cheap hint but not the parser's actual rid.
    post(7);
    on_line("GEN 24 rid=7 rid=9 1,2");
    assert(waiting.size() == 1 && parsed == 5 && in.stopped(7));
    for (int i = 0; i < 100; ++i) on_line("GEN 24 rid=" + std::to_string(100+i) + " 1,2");
    assert(waiting.size() == 101 && parsed == 5);

    // The sole push_front is a failed attempt to admit the old front.
    // It does not insert a new line. A new STOP must rescan that old prefix.
    auto retry_front = [&] {
        const int best = -1;
        std::string ln = waiting.front();
        waiting.pop_front();
""" + retry + r"""
        std::abort();
    };
    post(501);
    settle();
    assert(parsed == 6);
    staging_lines = true;
    on_line("GEN 24 rid=500 4,5");
    on_line("GEN 24 rid=501 4,5,6");
    retry_front();
    staging_lines = false;
    settle();
    assert(parsed == 7 && !in.stopped(501) && waiting.size() == 102);
    assert(waiting.front() == "GEN 24 rid=7 rid=9 1,2" && waiting.back() == "GEN 24 rid=500 4,5");
    retry_front();
    post(100);
    on_line("GEN 24 rid=502 4,5");
    assert(waiting.size() == 102 && parsed == 9 && !in.stopped(100));
    assert(waiting[1] == "GEN 24 rid=101 1,2");
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class WaitingStop17Test(unittest.TestCase):
    def test_queued_stop(self):
        flags = ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="strata-stop17-") as tmp:
            binary = Path(tmp) / "waiting_stop17"
            subprocess.run([CXX, *flags, "-x", "c++", "-", "-o", str(binary)],
                           input=harness(), text=True, check=True, cwd=tmp)
            output = subprocess.check_output([str(binary)], cwd=tmp, timeout=15, text=True)
        expected = [(2, 2), (3, 4), (5, 3), (4, 2), (501, 3), (100, 2)]
        self.assertEqual(output.splitlines(), [
            f"DONE {rid} 0 {tokens} 0.0 0.0 cancel 0 0 0 0 0" for rid, tokens in expected
        ])


if __name__ == "__main__":
    unittest.main()
