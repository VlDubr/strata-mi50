#!/usr/bin/env python3
"""Exercise the actual startup checksum loop with controlled read errors and misaligned tails."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CXX = os.environ.get("CXX", "c++")
SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def harness():
    source = (SRC / "ds4_main.cpp").read_text(encoding="utf-8")
    start = source.index("enum class SsdVerify")
    proof = source[start:source.index("#endif", start)]
    start = source.index("std::unique_ptr<SsdPipe17> scan_pipe;")
    gate = source[start:source.index("#endif", start) + len("#endif")]
    new = "scan_pipe = std::make_unique"
    assert gate.count(new) == 1
    gate = gate.replace(new, """if (test == 4) throw std::bad_alloc();
                    if (test == 5) throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
                    scan_pipe = std::make_unique""")
    return CPP.replace("@PROOF@", proof).replace("@GATE@", gate)


CPP = r"""
#include <algorithm>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#define STRATA_EXPERIMENTAL_GFX906 1
#define STRATA_USE_HIP 1
namespace strata::core {
constexpr uint64_t kMFlashPageBytes=4096;
enum class MFlashTransport { FileDirect, RawLocal };
struct MFlashExtent { uint64_t first_page, page_count; };
struct MFlashKvStore {
    MFlashTransport type=MFlashTransport::FileDirect;
    MFlashTransport transport() const { return type; }
    int fault=-1, calls=0;
    uint64_t read=0;
    std::vector<uint8_t> data;
    void reset(int bad=-1) { fault=bad; calls=0; read=0; }
    bool read_pages(MFlashExtent ext,uint64_t offset,uint64_t n,void* dst,std::string& err) {
        assert(ext.first_page==5 && n && n<=1024 && offset+n<=ext.page_count);
        assert(uintptr_t(dst)%4096==0 && offset==read);
        if(calls++==fault){err="mock IO";return false;}
        std::memcpy(dst,data.data()+4096*offset,n*4096);
        read+=n;
        return true;
    }
};
}
@PROOF@
using namespace strata::core;
constexpr uint64_t Mi=1<<20;
uint64_t reference(const uint8_t* b,size_t n) {
    uint64_t h=14695981039346656037ull;
    for(size_t i=0;i<n;++i) h=(h^b[i])*1099511628211ull;
    return h;
}
void guards() {
    MFlashKvStore store;
    auto* kv_store=&store;
    for(int test=0;test<6;++test){
        bool ssd_store_open=test!=1;
        store.type=test==2 ? MFlashTransport::RawLocal : MFlashTransport::FileDirect;
        setenv("DS4_MI50_SLOT_PIPE17",test==3?"01":"1",1);
        std::vector<uint8_t> scan_scratch;
@GATE@
        assert(bool(scan_pipe)==(test==0));
    }
}
void correctness(){
    guards();
    MFlashKvStore store;
    store.data.resize(14*Mi);
    for(size_t i=0;i<store.data.size();++i) store.data[i]=uint8_t(i*193+(i>>12));
    std::vector<uint8_t> raw;
    SsdPipe17 pipe;
    for(size_t n:{1u,4095u,4096u,4097u,4194303u,4194304u,4194305u,8388608u,12987321u}){
        const uint64_t expected=reference(store.data.data(),n);
        const uint64_t pages=(n+4095)/4096;
        const int chunks=int((pages+1023)/1024);
        for(bool warm:{false,true})for(int fault=-2;fault<chunks;++fault){
            if(fault==-2)store.data[n-1]^=1;
            for(int which:{0,1}){
                store.reset(fault);
                std::string err;
                std::vector<uint8_t> dst;
                if(warm) dst.reserve(n);
                auto result=ssd_slot_checksum(store,{5,pages},n,expected,err,raw,warm?&dst:nullptr,which?&pipe:nullptr);
                assert(result==(fault==-2? SsdVerify::Corrupt : fault>=0? SsdVerify::IoError:SsdVerify::Ok));
                assert((result==SsdVerify::Ok)==err.empty());
                assert(store.calls==(fault>=0?fault+1:chunks));
                assert(store.read==(fault>=0?uint64_t(fault)*1024:pages));
                assert(dst.size()==(warm?std::min(n,size_t(store.read*4096)):0));
                if(!dst.empty())assert(!std::memcmp(dst.data(),store.data.data(),dst.size()));
            }
            if(fault==-2)store.data[n-1]^=1;
        }
    }
    puts("boundary, corrupt, IO errors, warm bytes, reuse, allocation/thread fallback OK");
}
int main() { correctness(); }
"""


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which(CXX), "requires Linux and C++17")
class SlotPipe17Test(unittest.TestCase):
    def test_checksum_and_io(self):
        flags = ["-std=c++17", "-pthread", "-O1", "-Wall", "-Wextra", "-Werror"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="slotpipe17-") as name:
            binary = Path(name) / "check"
            subprocess.run([CXX, *flags, "-x", "c++", "-", "-o", str(binary)],
                           input=harness(), text=True, check=True)
            subprocess.run([binary], check=True, timeout=35, capture_output=True)


if __name__ == "__main__":
    unittest.main()
