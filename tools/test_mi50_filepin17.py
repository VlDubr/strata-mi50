"""CPU-only FILEPIN17 regression tests. No GPU or model files are required."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


MODEL = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50/ds4_model.cu"


def between(text, begin, end):
    start = text.index(begin)
    return text[start:text.index(end, start)]


def host_source(model):
    """Compile the real interval builder, rollback, staging and decode accessors."""
    hooks = between(model, "    struct Pin17 {", "    bool ram_pinned = false;")
    pointers = between(model, "    const uint8_t* copy_ptr17(", "    size_t mx_part_bytes(")
    rows = between(model, "    const uint8_t* mx_part_ptr(", "    void blob_to_ram(")
    flow = between(model, "    void flow_push(", "        if (in_ram)   // (copied into staging")
    cpu = between(model, "    bool copy_experts(", "        // Every CPU-lane expert is in RAM")
    worker = between(cpu[cpu.index("ji.fetch_add(1)"):], "                    for (int r = 0; r < 3; ++r)", "#if")
    commit = between(cpu, "        if (use_file17) {", "#endif")
    report = between(model[model.index("    if (std::getenv(\"DS4_PLACE_HASH\"))"):],
                     "        if (filepin17)\n", "        else if (copy_mode)")
    return r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>
#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1

constexpr int cudaHostRegisterReadOnly = 8, cudaSuccess = 0;
constexpr size_t page = 4096, n = 512, bytes = 8 * page;
static int reject = -1, registrations = 0, releases = 0;
static bool release_error = false;
static std::set<void*> pinned;
int cudaHostRegister(void* p, size_t count, unsigned mode) {
    assert(mode == cudaHostRegisterReadOnly && !(uintptr_t(p) % page) && !(count % page));
    if (registrations++ == reject) return 801;
    assert(pinned.insert(p).second);
    return 0;
}
int cudaHostUnregister(void* p) {
    assert(pinned.erase(p) == 1);
    ++releases;
    return release_error ? 1 : 0;
}
int cudaGetLastError() { return 0; }
double now_ms() { return 0; }
uint64_t ram_avail(bool) { return 100ull << 30; }
namespace os {
void anon_free(uint8_t* p, size_t size) { assert(munmap(p, size) == 0); }
}

struct Layer {
    int il = 0, nm = 1;
    int mx_file[3] = {0, 0, 0};
    size_t mx_off[3] = {32, 3 * page + 16, 7 * page - 128};
    size_t mx_stride[3] = {n, n, n};
    std::vector<int> ram{0};
    struct { size_t trellis[3] = {0, n, 2 * n}; } lay;
};
struct Chunk {
    struct Item { int il, mi, k, e, v; const uint8_t* src[3]{}; };
    std::vector<Item> items;
    int it_ram = 0;
};
struct Store {
    int find(int, int) const { return -1; }
    const uint8_t* mat(int, int) const { return nullptr; }
    const uint8_t* blob(int) const { return nullptr; }
};
struct Model {
    struct Pack {
        int fd = -1, reads = 0;
        std::vector<std::pair<uint8_t*,size_t>> maps;
        const uint8_t* at(int f, size_t off) const { return maps.at(f).first + off; }
        bool read_at(int f, size_t off, size_t count, void* dst) {
            assert(f == 0 && pinned.empty());
            ++reads;
            return pread(fd, dst, count, off) == ssize_t(count);
        }
    } pk;
    std::vector<std::array<uint8_t*,2>> ram_part;
    std::vector<std::array<size_t,4>> cp_lay{{0,n,2*n,3*n}};
    std::vector<uint8_t*> ram_slots, ram_chunks;
    std::vector<size_t> ram_chunk_bytes;
    int NH = 1;
    Store* store = nullptr;
    bool copy_mode = true, ram_pinned = false;
    int mx_n(int) const { return 1; }
    size_t mx_row_b(const Layer&, int) const { return n; }
    size_t mx_read_off(const Layer&, int, int) const { return 0; }
""" + hooks + pointers + rows + flow + r"""
        assert(false && "RAM path did not publish source pointers");
    }
    bool run(const Layer& l, bool requested, std::string& err) {
        struct { int e = 0, slot = 0; } j;
        auto* base = (uint8_t*)mmap(nullptr,page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        assert(base != MAP_FAILED);
        ram_chunks.push_back(base);
        ram_chunk_bytes.push_back(page);
        ram_part.push_back({base,nullptr});
        roles17.resize(1);
        std::vector<Pin17> spans17;
        for (int r=0; r<3; ++r) {
            roles17[0][r] = pk.at(0,l.mx_off[r]);
            spans17.push_back({0,l.mx_off[r],l.mx_off[r]+n});
        }
        size_t bytes17 = 0;
        assert(pin_ranges17(spans17,bytes17) && spans17.size()==3 && bytes17==4*page);
        const uint64_t reserve17 = 47ull << 30;
        const int probe = requested ? pin17(spans17,true) : 0;
        if (probe < 0) return false;
        bool use_file17 = probe == 1;
        for (int attempt=0;;++attempt) {
            assert(attempt < 2);
            std::vector<uint8_t> bounce17(use_file17 ? n : 0);
            struct { void store(bool) { assert(false && "pread failed"); } } bad;
""" + worker + commit + r"""
            break;
        }
        if (!filepin17) {
            assert(pinned.empty() && ram_part.at(0)[0] == base);
            assert(cudaHostRegister(base,page,cudaHostRegisterReadOnly)==cudaSuccess);
            ram_pinned=true;
        }
        return true;
    }
};
void trial(int fd, uint8_t* p, bool enabled, int failure, bool cleanup_error=false) {
    registrations=releases=0; reject=failure; release_error=cleanup_error;
    Model m; Layer l;
    m.pk.fd=fd;
    m.pk.maps.push_back({p,bytes});
    std::string err;
    bool loaded=m.run(l,enabled,err);
    if (cleanup_error) {
        assert(!loaded && pinned.empty() && m.pk.reads==0);
        os::anon_free(m.ram_chunks.at(0),page);
        return;
    }
    const bool direct=enabled && failure<0;
    assert(loaded && m.filepin17==direct && m.ram_pinned);
    assert(m.pk.reads == (enabled && failure>0 ? 6 : 3));
    assert(pinned.size()==(direct?3:1));
    if (direct) assert(m.ram_part.empty() && m.ram_chunks.empty());
    else assert(pinned.count(m.ram_chunks.at(0))==1);
    Chunk c;
    m.flow_push(c,l,0,1,0,2);
    assert(c.it_ram==1 && c.items.size()==1);
    std::array<uint8_t,3*n> blob{};
    m.ram_to_blob(l,0,blob.data());
    for (int r=0;r<3;++r) {
        const auto* expected=direct ? p+l.mx_off[r] : m.ram_chunks.at(0)+r*n;
        assert(m.mx_mat(l,0,r)==expected);
        assert(m.mx_part_ptr(l,0,r,0)==expected);
        assert(c.items.at(0).src[r]==expected);
        assert(!memcmp(expected,p+l.mx_off[r],n));
        assert(!memcmp(blob.data()+r*n,expected,n));
    }
    if (direct) assert(m.unpin17());
    else {
        assert(cudaHostUnregister(m.ram_chunks.at(0))==cudaSuccess);
        os::anon_free(m.ram_chunks.at(0),page);
    }
    assert(pinned.empty() && releases==registrations-(failure>=0));
}
void unions() {
    std::mt19937 rng(17);
    for (int i=0;i<200;++i) {
        std::vector<Model::Pin17> spans;
        bool seen[2][64]{};
        for(int j=0;j<90;++j) {
            size_t f=rng()%2, lo=rng()%(63*page), hi=lo+1+rng()%page;
            spans.push_back({f,lo,hi});
            for(size_t k=lo/page;k<=(hi-1)/page;++k) seen[f][k]=true;
        }
        size_t total=0, visited=0;
        assert(Model::pin_ranges17(spans,total));
        for(auto s:spans) for(size_t k=s.lo/page;k<s.hi/page;++k) {
            assert(seen[s.file][k]); seen[s.file][k]=false; ++visited;
        }
        assert(total==visited*page);
        for(auto& row:seen) for(bool used:row) assert(!used);
    }
}
static void check_report() {
    const bool filepin17 = true;
    const int ram_held = 4719;
    const size_t hb_ = 53867059200ull;
    const auto cpu_threads = [] { return 16; };
    char line[200]{};
""" + report + r"""
    assert(std::string(line) == "ds4 filepin17 CPU experts=4719 in-place bytes=53867059200 threads=16\n");
}
int main() {
    check_report();
    unions();
    int fd=memfd_create("filepin17",MFD_CLOEXEC);
    assert(fd>=0);
    std::mt19937 rng(42);
    std::vector<uint8_t> data(bytes);
    for(auto& v:data) v=uint8_t(rng());
    assert(write(fd,data.data(),bytes)==ssize_t(bytes));
    auto* p=(uint8_t*)mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);
    assert(p!=MAP_FAILED);
    if (mlock(p,4*page)) { perror("mlock"); return 77; }
    assert(!munlock(p,4*page));
    trial(fd,p,false,-1);
    trial(fd,p,true,-1);
    trial(fd,p,true,0); // probe refused, one stock read pass
    trial(fd,p,true,1); // first full registration refused
    trial(fd,p,true,3); // release two spans before filling anonymous memory
    trial(fd,p,true,-1,true); // unsafe rollback must stop
    assert(!munmap(p,bytes) && !close(fd));
    puts("PASS FILEPIN17 CPU and prompt pointers, rollback, exact page unions");
}
"""


class FilePin17(unittest.TestCase):
    def test_registration_and_cpu_consumers(self):
        if not sys.platform.startswith("linux") or os.sysconf("SC_PAGE_SIZE") != 4096:
            self.skipTest("requires Linux with 4 KiB pages")
        compiler = os.environ.get("CXX", "c++")
        if not shutil.which(compiler):
            self.skipTest("requires a C++17 compiler")
        source = host_source(MODEL.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "filepin17"
            subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror=format", "-x", "c++", "-", "-o", str(exe)],
                           input=source, text=True, check=True, timeout=90)
            run = subprocess.run([str(exe)], text=True, capture_output=True, timeout=30)
        if run.returncode == 77:
            self.skipTest(run.stderr.strip())
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("PASS FILEPIN17 CPU and prompt pointers", run.stdout)
        self.assertIn("register_failed=0 code=801", run.stderr)
        self.assertIn("register_failed=2 code=801", run.stderr)
        self.assertIn("unregister_failed=", run.stderr)
        self.assertEqual(run.stderr.count("fallback=1"), 2)


if __name__ == "__main__":
    unittest.main()
