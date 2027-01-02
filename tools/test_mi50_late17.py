"""DS4_MI50_LATE17: a compact row admitted after a full context left early.

CXX=g++ UBSAN=1 python3 -B tools/test_mi50_late17.py

Reuses test_mi50_short17's host model and the scheduler source verbatim, with
a driver that releases full contexts (STOP or length) while a compact row
lives and posts lines once a given request has left.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_mi50_short17 as s17  # noqa: E402


DRIVER = r"""
    // LATE_LIMITS=<rid>:<limit>,...  (the others LATE_LONG, 100)
    std::vector<long long> limits(8, std::getenv("LATE_LONG") ? std::atoll(std::getenv("LATE_LONG")) : 100);
    if (const char* v = std::getenv("LATE_LIMITS")) {
        std::stringstream ss(v);
        for (std::string kv; std::getline(ss, kv, ',');) {
            const size_t c = kv.find(':');
            limits.at((size_t) std::stoi(kv.substr(0, c)) - 1) = std::stoll(kv.substr(c + 1));
        }
    }
    for (int i=0; i<8; ++i) {
        auto a = std::make_unique<Act>();
        a->seq = i;
        a->r.seed = a->r.rid = seq_rid[i] = i+1;
        a->r.ids = {42};
        a->tok = (i+1)*100;
        a->counter = 1;
        a->limit = limits[(size_t) i];
        acts.push_back(std::move(a));
    }
    m.compact_live = [&] {
        return std::any_of(acts.begin(), acts.end(), [](const std::unique_ptr<Act>& a) {
            return (a->seq >= 8 || a->input_left) && !a->done && !a->reading;
        });
    };
    if (m.mode == "context-edge") m.position[7] = m.max_context() - 47;
    if (m.mode == "survivor-edge") m.position[1] = m.max_context() - 127;
    if (m.mode == "prestop" || m.mode == "prestop-release") {
        in.stop_rids.push_back(m.mode == "prestop" ? 9 : 8);
        ++in.stop_epoch;
    }
    m.interrupt = [&] {
        if ((m.mode == "stop-release" || m.mode == "stop-arrival") && m.position[8] == 2) {
            in.stop_rids.push_back(m.mode == "stop-release" ? 8 : 9);
            ++in.stop_epoch;
        }
        if (m.mode == "prefix-stop" && follow_live17 && m.position[8] == 2) {
            in.stop_rids.push_back(11);
            ++in.stop_epoch;
        }
    };
    // "@<rid> <line>": posted at the end of the turn in which <rid> left.
    // STOP <rid> and QUIT act as the reader's; GEN lines join the queue.
    std::deque<std::pair<long long, std::string>> incoming;
    for (std::string line; std::getline(std::cin, line);) {
        if (line.rfind("@", 0) == 0) {
            const size_t sp = line.find(' ');
            incoming.emplace_back(std::stoll(line.substr(1, sp - 1)), line.substr(sp + 1));
        } else {
            waiting.push_back(line);
            ++lines_taken;
            ++lines_posted;
        }
    }
    std::vector<long long> left;
    std::vector<size_t> occupied;
    // Use production FIFO and STOP logic. Only the ordinary prefill is a stub.
    const auto admit = [&](const std::string& line) {
        auto slot = std::find(seq_rid.begin(), seq_rid.end(), -1LL);
        assert(slot != seq_rid.end() && !short_live && !m.entered && m.seq_bound() < nseq);
        occupied.push_back((size_t) (slot - seq_rid.begin()));
        *slot = -2;   // occupied until the end of the simulation
        std::printf("ORDINARY %s\n", line.c_str());
    };
    @ADMIT_WAITING@
    admit_waiting();
    admit_short();
    assert(m.slot == 3);
    std::printf("ADMITTED %d\n", short_live);
    for (int turns=0; !acts.empty(); ++turns) {
        assert(turns < 1000);
        std::vector<long long> before;
        for (auto& a : acts) before.push_back(a->r.rid);
        round_turn();
        assert(!m.entered);
        if (m.mode == "same" && short_live == 1 && acts.size() == 9 &&
            acts.back()->done && !acts.front()->done) {
            // Terminal full and compact rows in the same finish_done pass.
            acts.front()->done = true;
            acts.front()->finish = "cancel";
        }
        finish_done(false);
        assert(short_live >= 0 && short_live <= 2 && short_granted <= 2);
        for (long long rid : before)
            if (std::none_of(acts.begin(), acts.end(), [&](const auto& a) { return a->r.rid == rid; }))
                left.push_back(rid);
        for (auto it = incoming.begin(); it != incoming.end();) {
            if (std::find(left.begin(), left.end(), it->first) == left.end()) {
                ++it;
                continue;
            }
            const std::string line = it->second;
            it = incoming.erase(it);
            std::printf("POST %s\n", line.c_str());
            if (line.rfind("STOP ", 0) == 0) {
                std::lock_guard<std::mutex> lk(in.mu);
                in.stop_rids.push_back(std::stoll(line.substr(5)));
                ++in.stop_epoch;
            } else if (line == "QUIT") {
                quit = true;
                in.stop_all = true;
            } else {
                waiting.push_back(line);
                ++lines_taken;
                ++lines_posted;
            }
        }
        if (!waiting.empty()) {
            const long long before_n = busy_n;
            if (const char* v = std::getenv("LATE_AGE")) busy_n += std::atoll(v);
            admit_waiting();
            busy_n = before_n;
        }
        admit_short();
    }
    assert(!short_live && !late_open17 && m.seq_bound() < 8);
    for (size_t i : occupied) {
        assert(seq_rid[i] == -2);
        seq_rid[i] = -1;
    }
    for (long long r : seq_rid) assert(r == -1);
    std::printf("BUSY %lld\n", busy_n);
    for (auto& line : waiting) std::printf("WAIT %s\n", line.c_str());
}
"""


def harness():
    saved = s17.DRIVER
    src = (s17.SOURCE / "ds4_main.cpp").read_text(encoding="utf-8")
    a = src.index("const auto admit_waiting =")
    b = src.index("\n        };", a) + len("\n        };")
    s17.DRIVER = DRIVER.replace("@ADMIT_WAITING@", src[a:b])
    try:
        return s17.harness()
    finally:
        s17.DRIVER = saved


def gen(rid, ids, limit, row, keys=''):
    # the host model ties a compact row's seed to its row: seed = row + 1
    return f'GEN {limit} rid={rid} seed={row + 1} {keys} ' + ','.join(map(str, ids))


A = gen(9, [2, 3], 20, 8)        # row 8, lives 22 steps
B = gen(10, [5], 2, 9)           # row 9, ends after 3 steps
C = gen(11, [7, 8], 3, 9)        # the late candidate (row 9 once B left)
D = gen(12, [9], 2, 9)
LONG = 'GEN 4 rid=13 seed=14 ' + ','.join(map(str, range(300)))


@unittest.skipUnless(shutil.which(s17.CXX), 'needs a C++17 compiler')
class Late17(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.binary = Path(tmp.name) / 'late17'
        flags = ['-std=c++17', '-pthread', '-g']
        if os.environ.get('UBSAN') == '1':
            flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
        subprocess.run([s17.CXX, *flags, '-I', str(s17.SOURCE), '-x', 'c++', '-', '-o', str(cls.binary)],
                       input=harness(), text=True, check=True, timeout=120)

    def simulate(self, *requests, late=True, short=True, pair=False, limits='', long=100, mode='pipe', width=0, age=0, split=False,
                 early=None, cohorts='auto'):
        env = {k: v for k, v in os.environ.items() if not k.startswith(('DS4_', 'STRATA_DS4_', 'MOCK_', 'LATE_'))}
        env.update(STRATA_DS4_PROMPT_BATCH='1', STRATA_DS4_SHORT_ROUNDS='32', DS4_MI50_SIDE17='1',
                   DS4_CPIPE_K=cohorts, DS4_PIPE_SAMPLE_BATCH='1', DS4_MI50_PAIR17=str(int(pair)),
                   DS4_MI50_SHORT17=str(int(short)), DS4_MI50_LATE17=str(int(late)), LATE_LONG=str(long))
        if early is not None:
            env["DS4_MI50_EARLY17"] = str(early)
        env['LATE_AGE'] = str(age)
        env['DS4_MI50_PREFIX_SPLIT17'] = str(int(split))
        if limits:
            env['LATE_LIMITS'] = limits
        env['DS4_MI50_PREFIX17'] = str(width)
        result = subprocess.run([str(self.binary), mode], env=env, text=True,
                                input=''.join(r + '\n' for r in requests), cwd=self.binary.parent,
                                capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout[-800:])
        self.lines = result.stdout.splitlines()
        self.assertNotIn('ERR', result.stdout)
        self.assertEqual(self.values('BUSY'), [sum(x.startswith('T ') for x in self.lines)])
        self.assertEqual(self.lines.count('ENTER'), self.lines.count('LEAVE'))
        for rid in range(1, 9):   # the full contexts: unchanged streams, each DONE once
            t = self.values('T', rid)
            feed = self.values('FEED', rid - 1)
            self.assertEqual(t, list(range(100 * rid, 100 * rid + len(t))))
            self.assertEqual(feed, t[:len(feed)])
            self.assertIn(len(t) - len(feed), (0, 1))
            self.assertEqual(self.values('PICK', rid - 1), list(range(1, len(feed) + 1)))
            self.assertEqual(len(self.done_rows(rid)), 1)
        return [s[5:] for s in self.lines if s.startswith('WAIT ')]

    def values(self, name, key=None):
        prefix = name + ' ' + ('' if key is None else str(key) + ' ')
        return [int(s[len(prefix):]) for s in self.lines if s.startswith(prefix)]

    def done_rows(self, rid):
        return [s.split() for s in self.lines if s.startswith(f'DONE {rid} ')]

    def at(self, prefix):
        return next(i for i, s in enumerate(self.lines) if s.startswith(prefix))

    def full(self, rid, n, reason):
        row = self.done_rows(rid)[0]
        self.assertEqual(row[2], str(n))
        self.assertEqual(row[6:], [reason, '0', '0', '0', '0', '0'])
        self.assertEqual(len(self.values('T', rid)), n)

    def compact(self, rid, row, nth, ids, n, reason='length'):
        # rows are reused in turn: look from this admission's RESET to its DONE
        start = [i for i, s in enumerate(self.lines) if s == f'RESET {row}'][nth]
        end = self.at(f'DONE {rid} ')
        seg = self.lines[start:end + 1]
        out = [(row + 1) * 100 + k for k in range(n)]
        self.assertEqual(self.values('T', rid), out)
        feed = [int(s.split()[2]) for s in seg if s.startswith(f'FEED {row} ')]
        self.assertEqual(feed, ids + out[:-1] if reason != 'cancel' else feed)
        self.assertEqual([int(s.split()[2]) for s in seg if s.startswith(f'PICK {row} ')], list(range(n)))
        d = self.done_rows(rid)
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0][2:4], [str(n), str(len(ids))])
        self.assertEqual(d[0][6], reason)

    def ordinary(self):
        return [s[9:] for s in self.lines if s.startswith('ORDINARY ')]

    def follow(self, *lines, **options):
        args = dict(limits="1:96", long=220, late=2, pair=True, width=2)
        args.update(options)
        return self.simulate(*lines, **args)

    def test_early_release_two_arrivals(self):
        # The model already delivered about twelve tokens per full row.
        # Test all residual lengths around a release at token 72, including
        # skew during the initial pipe drain. R has rid 8 and compact A,B use 9,10.
        x, y = list(range(5, 89)), list(range(101, 184))
        a, b = gen(9, x, 32, 8), gen(10, y, 32, 9)
        for left in (48, 54, 58, 59, 60, 63, 64):
            for split in (False, True):
                with self.subTest(left=left, split=split):
                    self.assertEqual(self.follow(a, "@8 "+b, limits=f"8:{left}", long=372,
                                                 early=1, split=split), [])
                    self.assertEqual(self.ordinary(), [])
                    self.assertEqual(self.values("RESET"), [8, 9])
                    self.assertLess(self.at("PP 9 "), self.at("DONE 8 "))
                    self.assertLess(self.at("DONE 8 "), self.at("RESET 9"))
                    self.assertLess(self.at("RESET 9"), self.at("DONE 9 "))
                    self.assertLess(self.at("PP 10 "), self.at("T 10 "))
                    self.compact(9, 8, 0, x, 32)
                    self.compact(10, 9, 0, y, 32)
                    self.full(8, left, "length")
                    for i in range(1, 8):
                        self.full(i, 372, "length")
                        for rid in (9, 10):
                            seg = self.lines[self.at(f"RESET {rid-1}"):self.at(f"PP {rid} ")]
                            self.assertTrue(any(line.startswith(f"T {i} ") for line in seg))

    def test_early_no_retroactive_admission(self):
        a = gen(9, list(range(5, 89)), 32, 8)
        # With no compact grant, an already released full row is ordinary.
        self.follow("@8 "+a, limits="8:60", long=372, early=1)
        self.assertEqual(self.ordinary(), [a])
        self.assertEqual(self.values("RESET"), [])
        self.assertLess(self.at("DONE 8 "), self.at("ORDINARY "))
        for split in (False, True):
            self.follow(a, limits="8:60", long=372, split=split)
            self.assertEqual(self.ordinary(), [a])
            self.assertEqual(self.values("RESET"), [])
            self.assertLess(self.at("DONE 8 "), self.at("ORDINARY "))

        self.follow(a, limits="8:60", long=372, early=1, mode="prestop-release")
        self.assertEqual(self.done_rows(8)[0][6], "cancel")
        self.assertEqual(self.ordinary(), [a])
        self.assertEqual(self.values("RESET"), [])

    def test_early_late_line_after_both_leave(self):
        # R leaves with A still active. Its late credit expires when A
        # finishes, so a delayed B takes the free full context exactly once.
        x = list(range(5, 89))
        self.follow(gen(9, x, 32, 8), "@9 "+B, limits="8:60", long=372,
                    early=1, cohorts="4", split=True)
        self.assertLess(self.at("DONE 8 "), self.at("DONE 9 "))
        self.assertLess(self.at("DONE 9 "), self.at("ORDINARY "))
        self.assertEqual(self.values("RESET"), [8])
        self.assertEqual(self.ordinary(), [B])
        self.compact(9, 8, 0, x, 32)
        for i in range(1, 8):
            self.full(i, 372, "length")

    def test_early_guards(self):
        a = gen(9, list(range(5, 89)), 32, 8)
        for change in (dict(early=None), dict(early=0), dict(early="01"), dict(early="1x"),
                       dict(limits="8:47"), dict(limits="7:55,8:60"), dict(limits="7:127,8:60"),
                       dict(cohorts="2"), dict(late=1), dict(width=4), dict(width="2x"), dict(pair=False),
                       dict(short=False), dict(mode="reset-fail"), dict(mode="context-edge"),
                       dict(mode="survivor-edge")):
            with self.subTest(**change):
                options = dict(early=1, limits="8:60", long=372)
                options.update(change)
                self.follow(a, **options)
                self.assertEqual(self.ordinary(), [a])
                self.assertEqual(self.values("T", 9), [])
        for lines in ((a, B), (a, LONG), (LONG, a), (gen(9, list(range(89)), 32, 8),),
                      (gen(9, [9], 33, 8),), (gen(9, [9], 32, 8, "spec=1"),)):
            with self.subTest(lines=lines):
                wait = self.follow(*lines, limits="8:48", long=372, early=1)
                self.assertEqual(self.values("RESET"), [])
                self.assertEqual(self.ordinary()+wait, list(lines))

    def test_early_stops(self):
        x, y = list(range(5, 89)), list(range(101, 184))
        a, b = gen(9, x, 32, 8), gen(10, y, 32, 9)
        for mode in ("prestop", "stop-arrival"):
            self.follow(a, limits="8:60", long=372, early=1, mode=mode)
            self.assertEqual(self.values("RESET"), [] if mode == "prestop" else [8])
            self.assertEqual(self.values("T", 9), [])
            self.assertEqual(len(self.done_rows(9)), 1)
            self.assertEqual(self.done_rows(9)[0][6], "cancel")
            self.assertEqual(self.ordinary(), [])
            for i in range(1, 8):
                self.full(i, 372, "length")
        # A is still reading when R stops. B joins after the release.
        for split in (False, True):
            self.follow(a, "@8 "+b, limits="8:60", long=372, early=1, mode="stop-release", split=split)
            self.assertEqual(self.ordinary(), [])
            self.assertEqual(self.done_rows(8)[0][6], "cancel")
            self.assertLess(self.at("DONE 8 "), self.at("RESET 9"))
            self.assertLess(self.at("RESET 9"), self.at("PP 9 "))
            self.compact(9, 8, 0, x, 32)
            self.compact(10, 9, 0, y, 32)
            for i in range(1, 8):
                self.full(i, 372, "length")

    def test_early_follow_and_unchanged_96(self):
        x, y = list(range(5, 89)), list(range(101, 184))
        for left, ids in ((60, x[:8]), (84, x)):
            for enabled in (None, 1):
                if left == 60 and enabled is None:
                    continue
                self.follow(gen(9, ids, 32, 8), "@8 "+gen(10, y, 32, 8), limits=f"8:{left}",
                            long=372, early=enabled, split=True)
                self.assertEqual(self.ordinary(), [])
                self.assertLess(self.at("DONE 9 "), self.at("DONE 8 "))
                self.assertEqual(self.values("RESET"), [8, 8])
                self.compact(9, 8, 0, ids, 32)
                self.compact(10, 8, 1, y, 32)
                if enabled is None:
                    unchanged = self.lines
                elif left == 84:
                    self.assertEqual(unchanged, self.lines)

    def test_turn_96_after_12(self):
        # The first twelve ordinary tokens have already reached the client.
        x, y = list(range(5, 89)), list(range(101, 185))
        self.follow(gen(9, x, 32, 8), "@1 "+gen(11, y, 32, 8), limits="1:84", long=372)
        self.assertLess(self.at("DONE 9 "), self.at("DONE 1 "))
        self.assertLess(self.at("DONE 1 "), self.at("PP 11 "))
        self.assertLess(self.at("DONE 11 "), self.at("DONE 2 "))
        self.assertEqual(self.ordinary(), [])
        self.compact(9, 8, 0, x, 32)
        self.compact(11, 8, 1, y, 32)
        self.full(1, 84, "length")
        for i in range(2, 9):
            self.full(i, 372, "length")

    def test_follow_prefix(self):
        for width in (2, 4):
            for size in (1, 2, 3, 5, 83, 84):
                with self.subTest(width=width, size=size):
                    ids = list(range(5, 5 + size))
                    line = gen(11, ids, 32, 8)
                    self.assertEqual(self.follow(A, "@1 "+line, width=width), [])
                    self.assertEqual(self.values("RESET"), [8, 8])
                    self.assertEqual(self.ordinary(), [])
                    self.compact(9, 8, 0, [2, 3], 20)
                    self.compact(11, 8, 1, ids, 32)
                    self.full(1, 96, "length")
                    for i in range(2, 9):
                        self.full(i, 220, "length")
                    start = self.at("DONE 1 ")
                    tail = self.lines[start:self.at("DONE 11 ")]
                    pref = [int(x.split()[-1]) for x in tail if x.startswith("PREFIX 7 1 ")]
                    self.assertEqual(sum(pref), size-1)
                    self.assertEqual(max(pref, default=0), min(width, size-1) if size <= 3 else width)
                    self.assertLess(self.at("PP 11 "), self.at("T 11 "))
                    if size > 1:
                        groups = [x for x in tail if x.startswith("GROUP ")]
                        self.assertEqual(groups[:4], ["GROUP 0 2", "GROUP 2 2", "GROUP 4 2", "GROUP 6 1"])
                    self.assertIn("GROUP 6 2", tail)

    def test_follow_boundaries(self):
        line = gen(11, [7, 8], 3, 8)
        for kwargs in (dict(age=112), dict(late=1), dict(late=False), dict(width=0), dict(width=3),
                       dict(pair=False), dict(short=False), dict(long=140), dict(limits="1:96,2:96")):
            with self.subTest(**kwargs):
                self.follow(A, "@1 "+line, **kwargs)
                self.assertEqual(self.ordinary(), [line])
                self.assertFalse(self.values("T", 11))
        for kwargs in (dict(age=111), dict(mode="same")):
            self.follow(A, "@1 "+line, **kwargs)
            self.compact(11, 8, 1, [7, 8], 3)
        self.follow(A, "@1 "+line, mode="reuse-fail")
        self.assertEqual(self.values("RESET"), [8, 8])
        self.assertEqual(self.ordinary(), [line])
        self.assertFalse(self.values("T", 11))
        self.follow("@1 "+line)
        self.assertEqual(self.ordinary(), [line])  # ordinary 7 + 0
        self.follow(A, B, "@1 "+line)
        self.assertEqual(self.ordinary(), [line])  # both compact admissions consumed

    def test_follow_once_fifo_stop(self):
        line = gen(11, [7, 8], 3, 8)
        self.follow(A, "@1 "+line, "@11 "+D)
        self.compact(11, 8, 1, [7, 8], 3)
        self.assertEqual(self.ordinary(), [D])
        for queue in ((line, D), (line, LONG), (LONG, line), (line.replace('GEN ', 'GENI '),),
                      (gen(11, list(range(96)), 32, 8),), (gen(11, [7], 33, 8),), (gen(11, [7], 3, 8, 'spec=1'),)):
            wait = self.follow(A, *("@1 "+q for q in queue))
            self.assertEqual(self.ordinary() + wait, list(queue))
            self.assertEqual(self.values("RESET"), [8])
        self.follow(A, "@1 STOP 11", "@1 "+line)
        self.assertEqual(self.done_rows(11)[0][6], "cancel")
        self.assertEqual(self.values("RESET"), [8])
        self.assertEqual(self.follow(A, "@1 QUIT", "@1 "+line), [line])
        self.assertEqual(self.values("RESET"), [8])
        self.follow(A, "@1 "+gen(11, list(range(5, 89)), 32, 8), mode="prefix-stop")
        self.assertEqual(self.done_rows(11)[0][6], "cancel")
        self.assertFalse(self.values("T", 11))
        self.assertFalse(self.values("PP", 11))

    def test_follow_second_release(self):
        ids = list(range(5, 100))
        line = gen(11, ids, 32, 8)
        limits = "1:96,2:166"
        self.follow(A, "@1 "+line, "@2 "+D, limits=limits, long=300)
        self.assertLess(self.at("DONE 2 "), self.at("DONE 11 "))
        self.assertEqual(self.values("RESET"), [8, 8])
        self.assertEqual(self.ordinary(), [D])
        self.assertLess(self.at("DONE 11 "), self.at("ORDINARY "))
        self.compact(11, 8, 1, ids, 32)
        # No renewal if the first opportunity has not been used.
        self.follow(A, "@2 "+line, limits=limits, long=300)
        self.assertEqual(self.values("RESET"), [8])
        self.assertEqual(self.ordinary(), [line])

    def test_follow_keeps_existing_live_pair(self):
        ids = list(range(4, 88))
        self.follow(gen(9, ids, 12, 8), B, "@10 STOP 1", "@10 "+C)
        self.assertEqual(self.values("RESET"), [8, 9, 9])
        self.compact(9, 8, 0, ids, 12)
        self.compact(10, 9, 0, [5], 2)
        self.compact(11, 9, 1, [7, 8], 3)
        self.assertLess(self.at('T 11 '), self.at('DONE 9 '))

    def test_accept_after_early_stop_and_seven_streams(self):
        for pair in (False, True):
            with self.subTest(pair=pair):
                self.assertEqual(self.simulate(A, B, '@10 STOP 1', f'@10 {C}', pair=pair), [])
                self.assertEqual(self.values('RESET'), [8, 9, 9])
                self.full(1, len(self.values('T', 1)), 'cancel')
                for rid in range(2, 9):
                    self.full(rid, 100, 'length')
                self.compact(9, 8, 0, [2, 3], 20)
                self.compact(10, 9, 0, [5], 2)
                self.compact(11, 9, 1, [7, 8], 3)
                # admitted only after the full context left, long before row 8 ended
                self.assertLess(self.at('DONE 1 '), self.lines.index('RESET 9', self.at('DONE 10 ')))
                self.assertLess(self.at('T 11 '), self.at('DONE 9 '))
                self.assertEqual(self.ordinary(), [])
                groups = [tuple(map(int, x.split()[1:])) for x in self.lines if x.startswith('GROUP ')]
                if pair:
                    self.assertTrue(all(n <= 2 for _, n in groups))

    def test_split_pair_after_early_release(self):
        for x, y in ((84, 83), (35, 3), (83, 95)):
            ids = list(range(10, 10+x))
            more = list(range(120, 120+y))
            self.assertEqual(self.simulate(gen(9, ids, 12, 8), B, "@10 STOP 1", "@10 "+gen(11, more, 9, 9),
                                           pair=True, width=2, long=160, split=True), [])
            self.assertIn("PREFIX 7 1 2", self.lines)
            self.assertIn("PREFIX 9 1 2", self.lines)
            drain = self.lines.index("LEAVE", self.lines.index("PREFIX 9 1 2"))
            # After a drain restore the usual row map, so a still-reading
            # second prompt can use both physical rows while the first samples.
            self.assertIn("GROUP 6 2", self.lines[drain+1:])
            if (x, y) == (83, 95):
                self.assertIn("PREFIX 8 1 2", self.lines[drain+1:self.at("DONE 9 ")])
            self.compact(9, 8, 0, ids, 12)
            self.compact(10, 9, 0, [5], 2)
            self.compact(11, 9, 1, more, 9)
            for i in range(2, 9):
                self.full(i, 160, "length")

    def test_split_skew_keeps_prefix_progress(self):
        # The second suffix must not regress to one token/turn behind
        # a fully-read first request. Verify both LATE17 modes.
        for mode in (1, 2):
            x, y = list(range(5, 40)), list(range(101, 196))
            for split in (False, True):
                self.assertEqual(self.simulate(gen(9, x, 32, 8), B, "@10 STOP 1", "@10 "+gen(11, y, 9, 9),
                                               pair=True, width=2, long=200, late=mode, split=split), [])
                self.compact(9, 8, 0, x, 32)
                self.compact(11, 9, 1, y, 9)
                if split: self.assertIn("PREFIX 8 1 2", self.lines[:self.at("DONE 9 ")])
                before = self.lines[:self.at("PP 11 ")]
                effort = sum(line.startswith("T 2 ") for line in before)
                if not split:
                    baseline = effort
                else:
                    self.assertLess(effort, baseline)

    def test_follow_release_96_split_unchanged(self):
        a,b=list(range(5,89)),list(range(101,184))
        for split in (False, True):
            self.follow(gen(9,a,32,8), "@1 "+gen(11,b,32,8), limits="1:84", long=372, split=split)
            self.assertEqual(self.ordinary(), [])
            self.assertLess(self.at("DONE 9 "),self.at("DONE 1 "))
            self.assertIn("PREFIX 7 1 2",self.lines[self.at("DONE 1 "):])
            self.compact(9,8,0,a,32)
            self.compact(11,8,1,b,32)
            if not split:
                reference = self.lines
            else:
                self.assertEqual(reference,self.lines)

    def test_prefix_rows_after_early_release(self):
        x, y = list(range(4, 88)), list(range(97, 180))
        for width in (2, 4):
            with self.subTest(width=width):
                self.assertEqual(self.simulate(gen(9, x, 12, 8), B, '@10 STOP 1', '@10 ' + gen(11, y, 9, 9),
                                               pair=True, width=width, long=150), [])
                self.assertIn(f'PREFIX 7 2 {width}', self.lines)
                self.full(1, len(self.values('T', 1)), 'cancel')
                for rid in range(2, 9):
                    self.full(rid, 150, 'length')
                self.compact(9, 8, 0, x, 12)
                self.compact(10, 9, 0, [5], 2)
                self.compact(11, 9, 1, y, 9)

    def test_accept_after_length_release(self):
        ids = list(range(2, 62))
        a = gen(9, ids, 20, 8)
        self.assertEqual(self.simulate(a, B, f'@1 {C}', limits='1:64', long=140), [])
        self.full(1, 64, 'length')
        self.compact(9, 8, 0, ids, 20)
        self.compact(11, 9, 1, [7, 8], 3)
        self.assertLess(self.at('DONE 1 '), self.at('T 11 '))
        self.assertLess(self.at('T 11 '), self.at('DONE 9 '))

    def test_switch_off(self):
        for kwargs in (dict(late=False), dict(short=False)):
            with self.subTest(**kwargs):
                self.assertEqual(self.simulate(A, B, '@10 STOP 1', f'@10 {C}', **kwargs), [])
                self.assertEqual(self.values('RESET'), [8, 9])
                self.assertEqual(self.values('T', 11), [])
                self.assertEqual(self.ordinary(), [C])
                self.assertGreater(self.at('ORDINARY '), self.at('DONE 9 '))

    def test_refuse_and_fifo(self):
        geni = C.replace('GEN ', 'GENI ', 1)
        cases = {
            'long head': (['@10 STOP 1', f'@10 {LONG}', f'@10 {D}'], [LONG]),
            'long behind': (['@10 STOP 1', f'@10 {C}', f'@10 {LONG}'], [C]),
            'bad head': (['@10 STOP 1', f'@10 {gen(11, [7], 33, 9)}', f'@10 {D}'], [gen(11, [7], 33, 9)]),
            'geni head': (['@10 STOP 1', f'@10 {geni}', f'@10 {D}'], [geni]),
            'no release': ([f'@10 {C}'], []),
        }
        for name, (lines, first) in cases.items():
            with self.subTest(name):
                wait = self.simulate(A, B, *lines)
                self.assertEqual(self.values('RESET'), [8, 9])
                for rid in (11, 12, 13):
                    self.assertEqual(self.values('T', rid), [])
                queued = self.ordinary() + wait
                self.assertEqual(queued[:len(first)], first)   # FIFO kept for the ordinary path
                if first:
                    self.assertGreater(self.at('ORDINARY '), self.at('DONE 9 '))

    def test_one_admission_per_opening(self):
        # C used the opening; D after C left waits for the ordinary path ...
        self.assertEqual(self.simulate(A, B, '@10 STOP 1', f'@10 {C}', f'@11 {D}'), [])
        self.assertEqual(self.values('RESET'), [8, 9, 9])
        self.assertEqual(self.ordinary(), [D])
        self.assertGreater(self.at('ORDINARY '), self.at('DONE 9 '))
        # ... unless another full context leaves while row 8 still lives
        self.assertEqual(self.simulate(A, B, '@10 STOP 1', f'@10 {C}', '@11 STOP 2', f'@11 {D}'), [])
        self.assertEqual(self.values('RESET'), [8, 9, 9, 9])
        self.compact(12, 9, 2, [9], 2)
        self.assertLess(self.at('DONE 2 '), self.at('T 12 '))
        self.assertEqual(self.ordinary(), [])
        # two releases before any use open once: one row, then the ordinary path
        self.assertEqual(self.simulate(A, B, '@10 STOP 1', '@10 STOP 2', f'@2 {C}', f'@2 {D}'), [])
        self.assertEqual(self.values('RESET'), [8, 9, 9])
        self.assertEqual(self.ordinary(), [D])

    def test_stop_and_quit(self):
        # STOP of a queued candidate before its GEN, then the next head takes the opening
        self.assertEqual(self.simulate(A, B, '@10 STOP 1', '@10 STOP 11', f'@10 {C}', f'@1 {D}'), [])
        self.assertEqual(len(self.done_rows(11)), 1)
        self.assertEqual(self.done_rows(11)[0][6], 'cancel')
        self.assertEqual(self.values('T', 11), [])
        self.assertEqual(self.values('RESET'), [8, 9, 9])
        self.compact(12, 9, 1, [9], 2)
        # STOP of the live compact row right after the late admission
        self.assertEqual(self.simulate(A, B, '@10 STOP 1', f'@10 {C}', '@11 STOP 9'), [])
        self.assertEqual(self.done_rows(9)[0][6], 'cancel')
        self.compact(11, 9, 1, [7, 8], 3)
        # QUIT: nothing admitted, the queue kept, every row ends
        self.assertEqual(self.simulate(A, B, '@10 STOP 1', '@1 QUIT', f'@1 {C}'), [C])
        self.assertEqual(self.values('RESET'), [8, 9])
        self.assertEqual(self.ordinary(), [])

    def test_later_long_line_not_starved(self):
        # a long line after the late row: no further late row ahead of it, and
        # it is the first ordinary admission once the compact rows are gone
        wait = self.simulate(A, B, '@10 STOP 1', f'@10 {C}', f'@11 {LONG}', '@11 STOP 2', f'@2 {D}')
        self.assertEqual(self.values('RESET'), [8, 9, 9])
        self.assertEqual((self.ordinary() + wait)[:2], [LONG, D])
        self.assertGreater(self.at('ORDINARY '), self.at('DONE 9 '))


if __name__ == '__main__':
    unittest.main()
