#!/usr/bin/env python3
"""Check the dedicated MI50 server's post-load THP policy. No changes to host settings.

Use MI50_TEST_THP=1 for a live test in a disposable process on Linux, or
--emit FILE to build the same probe independently on the inference host.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CXX = os.environ.get('CXX', 'c++')
SRC = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50'


def extract(name, func):
    text = (SRC / name).read_text(encoding="utf-8")
    first = text.index(func)
    return text[first:text.index('\n}', first) + 2]


def probe():
    fn = extract("ds4_main.cpp", "static bool disable_future_thp17()")
    return INCLUDES + fn + "\n\n" + DRIVER


INCLUDES = r"""#include <sys/prctl.h>
#include <sys/mman.h>
#include <sys/utsname.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

// Process-wide and inherited across fork/exec. Keep this in the dedicated
// server after first touch, never in the allocator or a decode worker.
"""
DRIVER = r"""namespace {
constexpr size_t H = 2u << 20;
constexpr size_t N = 32u << 20;
[[noreturn]] void fail(const char* msg, int code = 1) {
    std::fprintf(stderr, "%s: %s\n", code == 77 ? "SKIP" : "FAIL", msg);
    std::exit(code);
}
struct Region {
    void* raw;
    unsigned char* data;
    unsigned char pattern;
    explicit Region(unsigned char v) : pattern(v) {
        // PROT_NONE on both sides keeps smaps from merging adjacent VMAs.
        raw = ::mmap(nullptr, N + 3*H, PROT_NONE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
        if (raw == MAP_FAILED) fail("mmap");
        auto address = (reinterpret_cast<uintptr_t>(raw) + 2*H - 1) & ~(uintptr_t(H) - 1);
        data = reinterpret_cast<unsigned char*>(address);
        if (::mprotect(data, N, PROT_READ | PROT_WRITE)) fail("mprotect");
        if (::madvise(data, N, MADV_HUGEPAGE)) fail("MADV_HUGEPAGE unavailable", 77);
        std::memset(data, pattern, N);
    }
    ~Region() { ::munmap(raw, N + 3*H); }
    void verify() const {
        for (size_t i = 0; i < N; ++i) if (data[i] != pattern) fail("data changed");
    }
};
struct Mapping { long huge_kb = -1; int eligible = -1; };
Mapping inspect(const Region& r, const char* stage) {
    std::FILE* fp = std::fopen("/proc/self/smaps", "r");
    if (!fp) fail("no smaps", 77);
    char line[1024];
    bool found = false;
    Mapping m;
    while (std::fgets(line,sizeof line,fp)) {
        unsigned long a, b;
        if (std::sscanf(line,"%lx-%lx",&a,&b) == 2) {
            if (found) break;
            found = a == reinterpret_cast<uintptr_t>(r.data) && b == a + N;
        } else if (found) {
            if (std::sscanf(line,"AnonHugePages: %ld kB",&m.huge_kb) == 1) continue;
            (void) std::sscanf(line,"THPeligible: %d",&m.eligible);
        }
    }
    std::fclose(fp);
    if (!found || m.huge_kb < 0 || m.eligible < 0) fail("missing smaps fields", 77);
    std::printf("%s size_kB=%zu AnonHugePages_kB=%ld THPeligible=%d\n",stage,N/1024,m.huge_kb,m.eligible);
    return m;
}
int state() {
    const int v = ::prctl(PR_GET_THP_DISABLE, 0UL, 0UL, 0UL, 0UL);
    if (v < 0) fail("PR_GET_THP_DISABLE unavailable", 77);
    return v;
}
}
int main() {
    utsname u{};
    if (::uname(&u)) fail("uname");
    const char* env = std::getenv("DS4_MI50_THP17");
    const bool on = env && !std::strcmp(env, "1");
    std::printf("kernel=%s %s %s enabled=%d prior=%d\n",u.sysname,u.release,u.machine,int(on),state());
    if (state() != 0) fail("inherited THP policy", 77);
    Region a(0x35);
    const auto first = inspect(a,"before");
    if (first.eligible != 1 || first.huge_kb == 0) fail("no initial THPs", 77);
    if (on && !disable_future_thp17()) fail("could not disable THP");
    if (state() != int(on)) fail("unexpected THP policy");
    const auto second = inspect(a,"after");
    Region b(0x37);
    const auto next = inspect(b,"new");
    ::sleep(1);
    const auto last = inspect(a,"retained");
    a.verify();
    b.verify();
    if (second.eligible != !on || last.eligible != !on || next.eligible != !on) fail("eligibility");
    if (second.huge_kb < first.huge_kb || last.huge_kb < first.huge_kb) fail("old THP coverage decreased");
    if (on && next.huge_kb) fail("new THP allocation");
    std::printf("PASS prior=0 after=%d content=unchanged\n",state());
}
"""

MOCK = r"""
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <vector>
#define PR_GET_THP_DISABLE 1
#define PR_SET_THP_DISABLE 2
int state=0, calls=0, error=0;
int prctl(int code, unsigned long a, unsigned long b, unsigned long c, unsigned long d) {
    ++calls;
    assert(!b && !c && !d);
    if (calls==error) { errno=EPERM; return -1; }
    if (code==1) { assert(a==0); return state; }
    assert(code==2 && a==1 && state==0);
    state=1;
    return 0;
}
@POLICY@
struct Impl {
    struct { bool glm5=false; } g;
    struct { bool gguf=true; } pk;
    bool copy_mode=true, store=false, filepin17=false;
    struct { bool expert_cache=false; } o;
    std::vector<int> ram_chunks{1};
    struct Dev { int id; };
    std::vector<Dev> devs{{0},{1},{2},{3}};
    struct Layer { int n_exp, n_vram; };
    std::vector<Layer> L{{384,268},{384,261}};
    int ram_held=239;
};
int bad=-1;
const char* isa="gfx906:sramecc+:xnack-";
struct cudaDeviceProp { const char* gcnArchName; };
constexpr int cudaSuccess=0;
int cudaGetDeviceProperties(cudaDeviceProp* p, int id) {
    p->gcnArchName=isa;
    return id==bad ? 1:0;
}
struct Model { Impl* p_; bool thp17_ready() const; };
@READY@
int main() {
    for (int e=1; e<=3; ++e) {
        calls=state=0; error=e;
        assert(!disable_future_thp17() && calls==e);
    }
    error=state=calls=0;
    assert(disable_future_thp17() && state==1 && calls==3);
    assert(disable_future_thp17() && calls==4);
    state=3;
    assert(!disable_future_thp17() && state==3 && calls==5);
    Impl p;
    Model m{&p};
    assert(m.thp17_ready());
    bad=2; assert(!m.thp17_ready()); bad=-1;
    isa="gfx9060"; assert(!m.thp17_ready());
    isa="gfx908"; assert(!m.thp17_ready());
    isa="gfx906"; assert(m.thp17_ready());
    p.ram_held--; assert(!m.thp17_ready()); p.ram_held++;
    p.o.expert_cache=true; assert(!m.thp17_ready()); p.o.expert_cache=false;
    p.store=true; assert(!m.thp17_ready()); p.store=false;
    p.copy_mode=false; assert(!m.thp17_ready()); p.copy_mode=true;
    p.g.glm5=true; assert(!m.thp17_ready()); p.g.glm5=false;
    p.pk.gguf=false; assert(!m.thp17_ready()); p.pk.gguf=true;
    p.ram_chunks.clear(); assert(!m.thp17_ready());
    p.filepin17=true; assert(m.thp17_ready());
    p.ram_held--; assert(!m.thp17_ready());
}
"""


@unittest.skipUnless(sys.platform.startswith('linux') and shutil.which(CXX), 'Linux C++17')
class Thp17(unittest.TestCase):
    def build_run(self, source, live=False):
        with tempfile.TemporaryDirectory() as name:
            binary = Path(name) / 'thp'
            flags = ['-std=c++17', '-Wall', '-Wextra', '-Werror', '-O2']
            if os.environ.get('UBSAN') == '1':
                flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
            subprocess.run([CXX, *flags, '-x', 'c++', '-', '-o', str(binary)],
                           input=source, text=True, check=True)
            for value in (['0', '1'] if live else ['0']):
                result = subprocess.run([binary], env=dict(os.environ, DS4_MI50_THP17=value),
                                        timeout=20, capture_output=True, text=True)
                if live and result.returncode == 77:
                    self.skipTest(result.stderr)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

    def test_device_guards_and_inheritance(self):
        src = MOCK.replace('@POLICY@', extract('ds4_main.cpp', 'static bool disable_future_thp17()'))
        self.build_run(src.replace('@READY@', extract('ds4_model.cu', 'bool Model::thp17_ready() const')))

    @unittest.skipUnless(os.environ.get("MI50_TEST_THP") == "1", "optional live THP allocation")
    def test_huge_pages_retained(self):
        self.build_run(probe(), True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--emit':
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--emit', type=Path, required=True)
        parser.parse_args().emit.write_bytes(probe().encode())
    else:
        unittest.main()
