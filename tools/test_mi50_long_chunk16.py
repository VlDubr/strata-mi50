#!/usr/bin/env python3
"""Host-only MI50 long-chunk eligibility, split, fallback and resume checks.

CXX=g++ UBSAN=1 python3 tools/test_mi50_long_chunk16.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_long_chunk16.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

if __package__:
    from . import test_mi50_resume as resume
else:
    import test_mi50_resume as resume


MODEL = (resume.SOURCE / 'ds4_model.cu').read_text(encoding='utf-8')


def section(start, end):
    a = MODEL.index(start)
    return MODEL[a:MODEL.index(end, a)]


LOAD = r'''
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <vector>
struct Load {
    int chunk = 768;
    struct { bool gguf = true; } pk;
    struct { bool glm5 = false; int dim = 5120, nl = 40, n_mtp = 0, ff = 2304, n_exp = 384; } g;
    struct { bool expert_cache = false; int prefill_chunk = 768, mmap_experts = 0; } o;
    struct Dev { int id; };
    std::vector<Dev> devs{{0}, {1}, {2}, {3}};
    std::vector<int> groups = std::vector<int>(4);
    bool borrow = false;
    bool one_gpu_or(const char* key) const { assert(!std::strcmp(key, "DS4_BORROW")); return borrow; }
    struct cudaDeviceProp { const char* gcnArchName; };
    static constexpr int cudaSuccess = 0;
    const char* arch[4] = {"gfx906", "gfx906:sramecc+", "gfx906", "gfx906:xnack-"};
    int failed = -1;
    int cudaGetDeviceProperties(cudaDeviceProp* p, int id) const {
        p->gcnArchName = arch[id];
        return id == failed;
    }
    @REQUEST@
};
int main() {
    Load l;
    const auto request = [&] { return l.requested_long_chunk16(nullptr); };
    unsetenv("DS4_MI50_MID_CHUNK17");
    assert(!l.requested_mid_chunk17(3072));
    for (const char* bad : {"", "1", " 1536", "1536 ", "3072x", "4096"}) {
        setenv("DS4_MI50_MID_CHUNK17", bad, 1);
        assert(!l.requested_mid_chunk17(4096));
    }
    for (int cap : {1536, 3072}) {
        setenv("DS4_MI50_MID_CHUNK17", cap == 1536 ? "1536" : "3072", 1);
        assert(!l.requested_mid_chunk17(0) && !l.requested_mid_chunk17(768));
#if defined(__linux__) && defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
        assert(l.requested_mid_chunk17(3072) == cap && l.requested_mid_chunk17(4096) == cap);
#else
        assert(!l.requested_mid_chunk17(3072));
#endif
    }
    unsetenv("DS4_FLOW");
    unsetenv("DS4_MI50_LONG_CHUNK16");
    setenv("DS4_PROMPT_REUSE", "40", 1);
    assert(!request());
    setenv("DS4_MI50_LONG_CHUNK16", "3072", 1);
#if defined(STRATA_EXPERIMENTAL_GFX906) && defined(STRATA_USE_HIP)
    assert(request() == 3072 && !l.requested_long_chunk16("768") && !l.requested_long_chunk16(""));
    for (int i = 0; i < 4; ++i) {
        l.failed = i;
        assert(!request());
        l.failed = -1;
        auto arch = l.arch[i];
        l.arch[i] = "gfx9060";
        assert(!request());
        l.arch[i] = arch;
    }
    l.borrow = true; assert(!request()); l.borrow = false;
    l.g.nl = 39; assert(!request()); l.g.nl = 40;
    l.g.dim = 4096; assert(!request()); l.g.dim = 5120;
    l.pk.gguf = false; assert(!request()); l.pk.gguf = true;
    l.o.prefill_chunk = 512; assert(!request()); l.o.prefill_chunk = 768;
    l.chunk = 384; assert(!request()); l.chunk = 768;
    l.o.expert_cache = true; assert(!request()); l.o.expert_cache = false;
    l.devs.pop_back(); assert(!request()); l.devs.push_back({3});
    l.groups.pop_back(); assert(!request()); l.groups.push_back(0);
    setenv("DS4_FLOW", "0", 1); assert(!request()); unsetenv("DS4_FLOW");
    assert(request() == 3072);
    setenv("DS4_PROMPT_REUSE", "0", 1); assert(!request());
    unsetenv("DS4_PROMPT_REUSE"); assert(!request());
#else
    assert(!request());
#endif
}
'''


SPLIT = r'''
    std::vector<int> standalone(int n, int take = -1) {
        const int yl = -1, keep = 0, a = 0, after = 0;
        const Marks* inner = nullptr;
        @SPLIT@
        const int took = take < 0 ? n : (int)(run.p0.at(take) - pos);
        @COMMIT@
        return run.T;
    }
    void shrink() {
        std::string aerr("test");
        do {
            @SHRINK@
            assert(false);
        } while (false);
        assert(aerr.empty() && workspace_chunk() == 768);
    }
    int expert_group(int T, int allocated) {
        struct { int C; } c{allocated};
        @GROUP@
        return set_cap;
    }
};

std::vector<int> expected(int n, int cap) {
    int count = 1 + (n - 1) / cap;
    int width = 1 + (n - 1) / count;
    std::vector<int> rows;
    for (; n > 0; n -= width) rows.push_back(std::min(n, width));
    return rows;
}

int main() {
    unsetenv("DS4_CHUNK_LOG");
    Trial t;
    assert(t.workspace_chunk() == 768 && t.standalone(131072) == expected(131072, 768));
    t.long_chunk16 = 3072;
    assert(t.workspace_chunk() == 3072 && t.chunk == 768);
    assert(t.expert_group(767, 3072) == 768 && t.expert_group(768, 3072) == 768);
    assert(t.expert_group(3000, 3072) == 3072 && t.expert_group(160, 192) == 192);
    for (int n : {160, 768, 769, 8192, 32767, 32768, 32769, 131072, 196608, 262143, 262144}) {
        t.pos = 0;
        auto rows = expected(n, n < 32768 ? 768 : 3072);
        assert(t.standalone(n) == rows && t.pos == n);
    }
    t.pos = 131072;
    assert(t.standalone(8192) == expected(8192, 768));
    assert(t.standalone(32768) == expected(32768, 768)); // restored prefix
    t.pos = 0;
    const int n = 131071;
    const auto rows = expected(n, 3072);
    const int split = int(rows.size()) - 3;
    assert(t.standalone(n, split) == rows);
    const int rest = n - t.pos;
    assert(rest < 32768 && t.prompt_rows16(rest - 1, t.pos) <= 768);
    t.seq_bind(2);
    assert(!t.long_resume16.next);
    t.seq_bind(0);
    assert(t.standalone(rest, 1) == std::vector<int>(rows.end() - 3, rows.end()));
    assert(t.standalone(n - t.pos) == std::vector<int>(rows.end() - 2, rows.end()));
    assert(!t.long_resume16.next && t.pos == n);
    t.shrink();
    t.pos = 0;
    assert(t.workspace_chunk() == 768 && t.standalone(n) == expected(n, 768));

    for (int cap : {1536, 3072}) {
        Trial mid;
        mid.long_chunk16 = 3072;
        mid.mid_chunk17 = cap;
        for (int length : {4095, 4096, 4097, 6145, 8192, 16384, 32767, 32768, 32769}) {
            auto plan = expected(length, length < 4096 ? 768 : length >= 32768 ? 3072 : cap);
            if (plan.size() < 4) plan = expected(length, (length+3)/4);
            mid.pos = 0;
            assert(mid.standalone(length, 2) == plan);
            int suffix = length - mid.pos;
            assert(mid.prompt_rows16(suffix-1, mid.pos) <= 768);
            if (length >= 4096) {
                mid.seq_bind(2);
                assert(!mid.long_resume16.next);
                mid.seq_bind(0);
                assert(mid.standalone(suffix) == std::vector<int>(plan.begin()+2,plan.end()));
            }
            mid.pos = 123;
            assert(mid.standalone(length) == expected(length, 768));
        }
        mid.shrink();
        mid.pos = 0;
        assert(mid.standalone(16384) == expected(16384, 768));

        Trial parallel;
        parallel.long_chunk16 = 3072;
        parallel.mid_chunk17 = cap;
        parallel.ids[1].assign(16384, 7);
        parallel.ids[2].assign(8192, 9);
        parallel.ids[3].assign(4096, 11);
        const auto first = expected(16384, cap);
        const int width = first.front();
        parallel.marks[1].clear();
        parallel.run({1}, {2*width}, 2);
        parallel.seq_bind(1);
        assert(parallel.prompt_rows16(16384-parallel.pos, parallel.pos) == width);
        parallel.run({2,1,3}, {8192,16384,4096});
        for (const auto& stage : parallel.trace) {
            assert(stage[1] == first);
            assert(stage[2] == expected(8192, cap == 1536 ? 1536 : 2048));
            assert(stage[3] == std::vector<int>(4,1024));
        }
        assert(!parallel.long_resume16.next && parallel.st.tokens == 28672);

        Trial handoff;
        handoff.long_chunk16 = 3072;
        handoff.mid_chunk17 = cap;
        handoff.ids[1].assign(4097, 7);
        handoff.marks[1].clear();
        handoff.run({1}, {3075}, 3);
        handoff.seq_bind(1);
        assert(handoff.standalone(1022) == std::vector<int>{1022});
        assert(handoff.pos == 4097 && !handoff.long_resume16.next);
    }

    Trial batch;
    batch.long_chunk16 = 3072;
    batch.ids[1].assign(n, 7);
    batch.ids[2].assign(8192, 9);
    batch.marks[1].clear();
    batch.run({1}, {split * rows.front()}, split);
    batch.seq_bind(1);
    assert(batch.prompt_rows16(rest, batch.pos) == rows.front());
    batch.run({2, 1}, {8192, n});
    for (const auto& stage : batch.trace) {
        assert(stage[1] == rows);
        assert(stage[2] == expected(8192, 768));
    }
    assert(!batch.long_resume16.next && batch.st.tokens == n + 8192);
}
'''


def schedule_harness():
    # Reuse the four real prompt workers, GPU stubs and trace checks. Increase
    # only the test's event storage so a 128K input fits in one submission.
    prefix = resume.harness().split('\n};\n\nint main() {')[0]
    prefix = (prefix.replace('chunk_rec[16]', 'chunk_rec[512]')
              .replace('chunk_done[16]', 'chunk_done[512]')
              .replace('return n <= 16;', 'return n <= 512;'))
    return prefix + (SPLIT.replace('@SPLIT@', section('const int per = prompt_rows16(n, pos)', 'if (a > 0) {'))
                     .replace('@COMMIT@', section('long_resume16 = per > chunk', 'st.tokens += took;'))
                     .replace('@SHRINK@', section('if (long_chunk16) {', 'if (slab_auto_grew_)'))
                     .replace('@GROUP@', section('const int set_cap = c.C', 'while (i0 < i1)')))


@unittest.skipUnless(shutil.which(resume.CXX), 'requires a C++17 compiler')
class LongChunkTest(unittest.TestCase):
    def compile_run(self, src, *options):
        flags = ['-std=c++17', '-pthread', '-I', str(resume.SOURCE), *options]
        if os.environ.get('UBSAN') == '1':
            flags.extend(['-fsanitize=undefined', '-fno-sanitize-recover=all'])
        with tempfile.TemporaryDirectory(prefix='strata-long-chunk-') as tmp:
            binary = Path(tmp) / 'test'
            subprocess.run([resume.CXX, *flags, '-x', 'c++', '-', '-o', str(binary)],
                           input=src, text=True, check=True)
            subprocess.run([str(binary)], cwd=tmp, timeout=15, check=True)

    def test_device_and_configuration(self):
        src = LOAD.replace('@REQUEST@', section('static int requested_mid_chunk17(', 'bool alloc_chunks('))
        for flags in [(), ('-DSTRATA_USE_HIP',), ('-DSTRATA_EXPERIMENTAL_GFX906',),
                      ('-DSTRATA_USE_HIP', '-DSTRATA_EXPERIMENTAL_GFX906')]:
            with self.subTest(flags=flags):
                self.compile_run(src, *flags)

    def test_split_batch_resume_and_retry(self):
        self.compile_run(schedule_harness())


if __name__ == '__main__':
    unittest.main()
