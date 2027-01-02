#!/usr/bin/env python3
"""Verify per-GPU prompt pools, memory accounting and fallback without a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


CXX = os.environ.get("CXX", "c++")
SOURCE = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50/ds4_model.cu"


HEAD = r"""
#include <atomic>
#include <thread>
#include <system_error>
#include <unistd.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
static constexpr uint64_t G=1ull<<30;
static std::unordered_map<std::string,std::string> files;
std::string read_file(const std::string& p){return files[p];}
"""
MOCK = r"""
struct cudaDeviceProp {const char* gcnArchName="gfx906:sramecc+";int warpSize=64;};
enum {cudaSuccess=0,cudaMemcpyDeviceToHost=1};
double now_ms(){return 0;}
int pins=0,unpins=0,maps=0;
bool bad_register=false, bad_map=false;
std::atomic<int> calls{0};
int fail_call=0;
#define MADV_POPULATE_WRITE 23
int madvise(void* addr,size_t bytes,int flag){
    assert(flag==23 && bytes%4096==0);
    if(++calls==fail_call){errno=ENOMEM;return -1;}
    memset(addr,0,bytes); return 0;
}
namespace os {
void* anon_alloc(size_t bytes,int,int){
    if(bad_map)return nullptr;
    ++maps;
    auto* p=new uint8_t[bytes];
    memset(p,0xa5,bytes);
    return p;
}
void anon_free(void* p,size_t){--maps;delete[] (uint8_t*)p;}
}
enum {cudaHostRegisterPortable=42};
int cudaHostRegister(void* p,size_t bytes,int flags){
    assert(flags==42 && bytes && !(bytes%4096) && maps==1);
    for(size_t j=0;j<bytes;j+=4096) assert(!((uint8_t*)p)[j]);
    if(bad_register)return 3;
    ++pins;return 0;
}
int cudaHostUnregister(void*){++unpins;return 0;}
int cudaGetLastError(){return 0;}
int cudaSetDevice(int){return 0;}
bool wrong=false;
int cudaGetDeviceProperties(cudaDeviceProp* p,int d){
    if(wrong && d==2)p->gcnArchName="gfx9060";
    return 0;
}
int dma=0,broken=-1;
int cudaMemcpy(uint8_t* d,const uint8_t* s,size_t n,int){
    if(++dma==broken)return 1;
    memcpy(d,s,n);return 0;
}
#define CK(x) do { if((x)) {err="DMA";return false;} } while(0)
struct Chunk {
    bool flow=true,borrow=false,direct=false,prompt_direct=true,bounds_ready=true,flow15=false,evict17=false;
};
struct Layout {int fmt=1;};
namespace gg {enum {kFmtMXFP4=1}; bool mx_experts(Layout){return false;}}
struct Layer {
    int il=0,grp=0,dev=0,nm=1,n_exp=384,n_main=96,pv_n=96,n_slots=96,prompt_slots=0;
    bool mtp=false,planned17=false;
    Layout lay;
    size_t blob=1;
    uint8_t raw[96*4]={};
    uint8_t *vram_base=raw,*prompt_shadow=nullptr;
};
struct Model {
    struct {bool expert_cache=false;} o;
    struct {bool gguf=true;} pk;
    struct {int dim=5120,ff=2304,n_exp=384,nl=40;} g;
    struct Dev {int id=0;};
    struct Group {std::vector<int> mem;};
    std::vector<Group> groups{4};
    std::vector<Dev> devs{4};
    Chunk st[4];
    std::vector<Chunk*> chunks{st,st+1,st+2,st+3};
    std::vector<Layer> L{40};
    bool ram_pinned=true,copy_mode=true;
    int NH=1,failed=0,flow=1;
    std::vector<size_t> attempts;
    std::vector<uint8_t> shadow;
    std::string err;
    Model(){
        dma=0; broken=-1;wrong=false;
        for(int d=0;d<4;++d) {devs[d].id=d; groups[d].mem.push_back(d);}
        for(int i=0;i<40;++i) {
            auto& l=L[i];l.il=i;l.dev=l.grp=i/10;l.blob=1+i%4;
            for(size_t j=0;j<sizeof(l.raw);++j)l.raw[j]=(uint8_t)(7*i+j);
        }
    }
    size_t unit(const Layer& l){return l.blob;}
    int env_tri(const char*){return flow;}
    bool halloc(uint8_t*& p,size_t bytes,std::string& why){
        attempts.push_back(bytes);
        if(failed>0){--failed;why="mock";return false;}
        assert(bytes<50000);shadow.assign(bytes+64,0xa5);p=shadow.data();return true;
    }
"""
CHECK = r"""
    void check(bool plan, int base=48){
        assert(init_prompt_shadow(err) && err.empty());
        const int chosen[4]={24,80,56,48};
        size_t off=0;
        for(auto& l:L){
            int n=plan?chosen[l.grp]:base;
            assert(l.prompt_slots==n && l.planned17==plan);
            if(!n){assert(!l.prompt_shadow);continue;}
            assert(l.prompt_shadow==shadow.data()+off);
            assert(!memcmp(l.prompt_shadow,l.raw+(l.n_main-n)*l.blob,n*l.blob));
            off+=n*l.blob;
        }
        if(base){
            assert(dma==40 && attempts.back()==off && shadow.size()==off+64);
            for(size_t i=off;i<shadow.size();++i)assert(shadow[i]==0xa5);
        }else assert(!dma);
    }
};
int main(){
    const char* key="DS4_MI50_REUSE_PLAN17";
    const char* layered="DS4_MI50_SHADOW_LAYERS17";
    unsetenv(layered);
    const char* value="24,80,56,48";
    setenv("DS4_PROMPT_REUSE","48",1);
    setenv("DS4_MI50_EVICT17","1",1);
    files["/proc/meminfo"]="MemAvailable: 52428800 kB\n";
    files["/proc/self/cgroup"]="0::/top/child\n";
    const std::string parent="/sys/fs/cgroup/top/", child=parent+"child/";
    files[child+"memory.max"]="max\n";
    files[parent+"memory.max"]=std::to_string(80*G);
    files[parent+"memory.current"]=std::to_string(62*G);
    files[parent+"memory.stat"]="file 8589934592\nshmem 5368709120\ninactive_file 4294967296\n";
    assert(ram_avail()==26*G && ram_avail(true)==21*G);
    for (const auto& k : {std::string("/proc/meminfo"), std::string("/proc/self/cgroup"),
                   child+"memory.max", parent+"memory.current"}) {
        const auto saved = files[k];
        files.erase(k);
        assert(ram_avail(true)==0);
        files[k] = saved;
    }
    int parsed[4];
    assert(Model::parse_reuse17(value,parsed));
    assert(Model::parse_reuse17("64,64,64,64",parsed));
    assert(!Model::parse_reuse17(nullptr,parsed));
    unsetenv(key);Model().check(false);
    for(const char* x:{"","2","24","24,","aa,40,40,40","23,48,48,48","81,48,48,48"," 48,48,48,48",
                      "48,48,48,48 ","48,48,48,48,","48;48,48,48","048,48,48,48","80,80,80,80",
                      "65,64,64,64","48,48,48,+1","48,48,48,48,48"}){
        assert(!Model::parse_reuse17(x,parsed));setenv(key,x,1);Model().check(false);
    }
    setenv(key,value,1);
#if defined(STRATA_USE_HIP)
    const char* flag="DS4_MI50_SHADOW_ANON17";
    setenv(flag,"timing",1);
    {Model m;m.check(true);assert(!pins && !maps);}
    setenv(flag,"1",1);
    {Model m;assert(m.init_prompt_shadow(m.err) && m.attempts.empty() && maps==1 && pins==1);
     size_t off=0;
     for(auto& l:m.L){
         size_t n=l.prompt_slots;
         assert(l.planned17 && l.prompt_shadow==m.shadow_anon17+off);
         assert(!memcmp(l.prompt_shadow,l.raw+(l.n_main-n)*l.blob,n*l.blob));
         off+=n*l.blob;
     }
     assert(m.shadow_len17>=off+64 && m.shadow_len17<off+64+4096 && dma==40);
     m.release_shadow_anon17();m.release_shadow_anon17();assert(unpins==1 && !maps);}
    {Model m;bad_register=true;m.check(true);bad_register=false;
     assert(!maps && pins==1 && unpins==1 && m.attempts.size()==1);}
    {Model m;broken=3;assert(!m.init_prompt_shadow(m.err) && m.err=="DMA");
     m.release_shadow_anon17();assert(!maps && unpins==2);}
    {Model m;uint8_t* p=nullptr;
     assert(!m.alloc_shadow_anon17(p,SIZE_MAX,21*G));
     assert(!m.alloc_shadow_anon17(p,4*G,21*G));
     assert(!m.alloc_shadow_anon17(p,4096,~uint64_t{0}));
     assert(!maps && !p);}
    {Model m;uint8_t* p=nullptr;
     assert(m.alloc_shadow_anon17(p,(16u<<20)+17,21*G));
     assert(m.shadow_len17==(16u<<20)+4096 && maps==1 && pins==3);
     m.release_shadow_anon17();assert(!maps && unpins==3);}
    {Model m;uint8_t* p=nullptr;calls=0;fail_call=2;
     assert(!m.alloc_shadow_anon17(p,(16u<<20)+17,21*G));
     assert(calls==2 && !maps && !p && pins==3);fail_call=0;}
    {Model m;bad_map=true;m.check(true);bad_map=false;assert(!maps && pins==3);}
    unsetenv(flag);
    {Model m;m.check(true);assert(m.attempts.size()==1);for(auto p:m.chunks)assert(p->evict17);}
    setenv(key,"48,64,64,48",1);
    const int expected[40]={
            48, 64, 56, 32, 40, 40, 64, 64, 32, 40,
            64, 72, 80, 48, 56, 64, 48, 64, 72, 64,
            72, 48, 64, 80, 48, 64, 72, 56, 72, 64,
            40, 48, 64, 40, 56, 64, 32, 32, 56, 48,
    };
    setenv(layered,"1",1);
    setenv(flag,"1",1);
    for(int scenario=0;scenario<4;++scenario){
        Model m; for(auto& l:m.L)l.blob=1;
        calls=0; fail_call=scenario?1:0; m.failed=scenario?scenario-1:0;
        assert(m.init_prompt_shadow(m.err) && m.err.empty());
        const int group[4]={48,64,64,48};
        size_t used=0;
        auto* base=scenario?m.shadow.data():m.shadow_anon17;
        assert(base && calls==1 && maps==(scenario==0));
        for(auto& l:m.L){
            int n=scenario==3?48:scenario==2?group[l.grp]:expected[l.il];
            assert(l.prompt_slots==n && l.planned17==(scenario!=3));
            assert(l.prompt_shadow==base+used);
            assert(!memcmp(l.prompt_shadow,l.raw+(l.n_main-n)*l.blob,n*l.blob));
            used+=n*l.blob;
        }
        assert(dma==40 && m.attempts.size()==(size_t)scenario);
        m.release_shadow_anon17();assert(!maps);
    }
    fail_call=0; unsetenv(flag);
    for(int scenario=0;scenario<8;++scenario){
        setenv(layered,scenario==0?"0":scenario==1?"01":scenario==2?"1 ":"1",1);
        Model m;
        for(auto& l:m.L)l.blob=1;
        if(scenario==3)m.L[12].pv_n=m.L[12].n_slots=m.L[12].n_main=72;
        if(scenario==4)m.L[1].blob=4; // larger than the first card's group budget
        if(scenario==5)m.failed=1;
        if(scenario==6)m.failed=2;
        assert(m.init_prompt_shadow(m.err) && m.err.empty());
        const int group[4]={48,64,64,48};
        size_t used=0;
        for(auto& l:m.L){
            int n=scenario==7?expected[l.il]:scenario==6?48:group[l.grp];
            assert(l.prompt_slots==n && l.planned17==(scenario!=6));
            assert(l.prompt_shadow==m.shadow.data()+used);
            assert(!memcmp(l.prompt_shadow,l.raw+(l.n_main-n)*l.blob,n*l.blob));
            used+=n*l.blob;
        }
        assert(dma==40 && used==m.attempts.back() && m.shadow.size()==used+64);
        assert(m.attempts.size()==(scenario==6?3u:scenario==5?2u:1u));
        for(size_t j=used;j<m.shadow.size();++j)assert(m.shadow[j]==0xa5);
    }
    setenv(key,value,1);
    Model().check(true);
    unsetenv(layered);
    {Model m;m.failed=1;m.check(false);assert(m.attempts.size()==2 && m.attempts[0]>m.attempts[1]);}
    {Model m;m.failed=2;m.check(false,0);assert(m.attempts.size()==2);}
    {Model m;wrong=true;m.check(false);}
    {Model m;m.L[15].n_main=m.L[15].n_slots=m.L[15].pv_n=79;m.check(false);}
    {Model m;m.L[16].dev=-1;m.check(false,0);}
    {Model m;m.chunks[1]=nullptr;m.check(false,0);}
    {Model m;m.L[8].blob=0;m.check(false,0);}
    {Model m;m.groups[1].mem[0]=0;m.check(false);}
    {Model m;m.L[11].grp=0;m.check(false);}
    {Model m;m.L[30].il=0;m.check(false);}
    {Model m;m.chunks[1]->bounds_ready=false;m.check(false);}
    {Model m;m.chunks[2]->prompt_direct=false;m.check(false);}
    {Model m;m.flow=0;m.check(false);}
    {Model m;m.L[1].blob=SIZE_MAX/48;m.check(false,0);assert(m.attempts.empty());}
    {Model m;broken=3;assert(!m.init_prompt_shadow(m.err) && m.err=="DMA" && m.attempts.size()==1);}
    {Model m;setenv(key,"32,80,64,80",1);
     for(auto& l:m.L)l.blob=l.grp==1?4:1;
     m.check(false);setenv(key,value,1);}
    {Model m;setenv("DS4_MI50_EVICT17","0",1);m.check(false);setenv("DS4_MI50_EVICT17","1",1);}
    {Model m;setenv("DS4_PROMPT_REUSE","40",1);m.check(false,40);setenv("DS4_PROMPT_REUSE","48",1);}
    files[parent+"memory.current"]=std::to_string(71*G);
    assert(ram_avail(true)==12*G && ram_avail()==17*G);
    {Model m;m.check(false);assert(m.attempts.size()==1);}
    files[parent+"memory.current"]=std::to_string(80*G);
    Model().check(false,0);
#else
    Model().check(false);
#endif
}
"""


def harness():
    src = SOURCE.read_text(encoding="utf-8")

    def section(start, after):
        i = src.index(start)
        return src[i:src.index(after, i)]

    return (HEAD + section("uint64_t ram_avail(", "// the device memory the experts") + MOCK
            + section("    static bool parse_reuse17(", "    static uint8_t* prompt_at(") + CHECK)


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which(CXX), "requires Linux and C++17")
class ReusePlan17Test(unittest.TestCase):
    def exercise(self, hip):
        flags = ["-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror", "-O1", "-DSTRATA_EXPERIMENTAL_GFX906"]
        if hip:
            flags += ["-DSTRATA_USE_HIP"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="strata-reuse-plan17-") as tmp:
            binary = Path(tmp) / "check"
            subprocess.run([CXX, *flags, "-x", "c++", "-", "-o", str(binary)], cwd=tmp,
                           input=harness(), text=True, check=True)
            result = subprocess.run([str(binary)], cwd=tmp, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr[-700:])

    def test_hip(self):
        self.exercise(True)

    def test_non_hip(self):
        self.exercise(False)


if __name__ == "__main__":
    unittest.main()
