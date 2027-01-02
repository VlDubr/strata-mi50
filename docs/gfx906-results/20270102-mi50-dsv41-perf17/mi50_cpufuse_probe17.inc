// CPU_FUSE17. Standalone scheduling probe generated from Strata MI50 sources.
// g++ -O3 -march=native -pthread -std=c++17 cpufuse17s.cpp -o /tmp/cpufuse17s
// /tmp/cpufuse17s [even_rounds=8] [calls=24] [weight_sets=16] [seed=1214] [gap_us=0]
// Selected production row kernels, no ggml linkage or runtime dispatch self-test.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cassert>
#include <immintrin.h>
#include <sched.h>
#include <pthread.h>
#include <random>
#include <string>

// @source src/dsv41_mi50/ds4_pool.hpp 1-6 a4fa5711eea03c17

// @source src/dsv41_mi50/ds4_pool.hpp 8-20 0c2c4faa4e7ffcaa
namespace strata::ds4::os {
// @source src/dsv41_mi50/ds4_os.hpp 574-584 50f5f7744b649949
}
// @source src/dsv41_mi50/ds4_pool.hpp 26-157 83067ba474584d2a

}
// @source src/dsv41_mi50/ds4_iq_pipeline.hpp 6-35 3cc714781e92eb06
// The last worker to publish completed GU tiles quantizes once. Never
// wait for a particular worker or for a pool ticket that has not started.
template<class Gate, class Quant, class Down>
inline void iq_fuse17(Pool& pool, Gate gate, Quant quant, Down down) {
    struct Work {
        Gate& gate;
        Quant& quant;
        Down& down;
        alignas(64) std::atomic<int> next_gate{0};
        alignas(64) std::atomic<int> left{65};
        alignas(64) std::atomic<int> next_down{0};
    } w{gate, quant, down};
    pool.run(16, [&w](int) {
        int count = 0;
        for (;;) {
            const int j = w.next_gate.fetch_add(1, std::memory_order_relaxed);
            if (j >= 64) break;
            w.gate(j);
            ++count;
        }
        // One publication per producer. The sentinel stays at 1 until
        // all quantized rows are written, including both rows for T=2.
        if (count && w.left.fetch_sub(count, std::memory_order_acq_rel) == count + 1) {
            w.quant();
            w.left.store(0, std::memory_order_release);
        } else {
            while (w.left.load(std::memory_order_acquire)) cpu_relax();
        }
        for (;;) {
            const int j = w.next_down.fetch_add(1, std::memory_order_relaxed);
            if (j >= 96) break;
            w.down(j);
// @source src/dsv41_mi50/ds4_iq_pipeline.hpp 32-36 c8c07c09062dad99

namespace strata::ds4::drain15 {
// @source src/dsv41_mi50/ds4_drain15.hpp 14-31 46dd29e3a38cc640

}
#define GGML_TABLE_BEGIN(type,name,n) alignas(64) static constexpr type name[n]={
#define GGML_TABLE_END() };
constexpr int QK_K=256;
struct block_q8_K {float d; int8_t qs[256]; int16_t bsums[16];};
struct block_iq2_xs {uint16_t d, qs[32]; uint8_t scales[8];};
static_assert(sizeof(block_q8_K)==292 && sizeof(block_iq2_xs)==74);
#define STRATA_ROWS_FN
#define D2_UNROLL8 _Pragma("GCC unroll 8")
#define DS4_HAVE_XXS_ZEN2
constexpr int GGML_TYPE_IQ2_XXS=16,GGML_TYPE_Q8_K=15;

// @source include/strata/quant/strata-quant-common.h 558-757 89d2d557acb97ad4
// @source src/dsv41_mi50/ds4_xxs_zen2.hpp 14-178 5e52ddf67fea781c

namespace strata::ds4::gguf {
// @source src/dsv41_mi50/ds4_gguf_cpu.hpp 24-29 f414caf176cf14f4

// @source src/kernels/cpu/iq_avx2.cpp 384-463 f5adb59cce08644f
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

// @source src/kernels/cpu/iq_avx2.cpp 184-197 3b93f666f080fe2b
// @source src/kernels/cpu/iq_avx2_rows.inl 31-37 196b138c71dbc2e1
// @source src/kernels/cpu/iq_avx2_rows.inl 595-686 ebaf20491cc82e54
// @source src/quant/x86/x86_helpers.inc 24-31 aa18164e103cbd8a
namespace d2_ {
// @source src/quant/x86/dot_avx2.cpp 980-985 7571f0445065a7fd
// @source src/quant/x86/dot_avx2.cpp 1222-1243 8950b0971b5e14a3

// @source src/quant/x86/dot_avx2.cpp 1328-1398 5ca3ec2753ce5080
}
// @source src/quant/x86/dot_avx2.cpp 1566-1594 2e4c002d6fb77a7f
// @source src/dsv41_mi50/ds4_iq_cpu.cpp 901-914 18827248e8c79a7a
// @source src/dsv41_mi50/ds4_iq_cpu.cpp 928-1029 981afd1247ae3d67

}}
inline void dots(int t,const uint8_t* w,size_t rb,int n,const void* const* act,int nt,float* const* out,int r0,int r1){
    assert(t==17);
    dot_iq2_xs_q8_K_mt_avx2(n,w,rb,act,nt,out,r0,r1,1.f);
}
inline void iq_cpu_quant(int type,const float* h,int n,void* out){
    assert(type==15);q8k_quant_avx2(h,out,n);
}
void iq_cpu_down(const IqCpu& fm,const uint8_t* w,const void* const* h,int nt,float* const* y,int lo,int hi){
    if(nt==2)q3k_zen17::rows(w,h,nt,y,lo,hi);
    else q3k_rows<1>(w,fm.d_row,fm.n_ff,h,y,lo,hi);
}

void iq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt, float* const* ff, int r0,
// @source src/dsv41_mi50/ds4_gg_cpu.cpp 364-367 af95855cb18cac9a
        {
// @source src/dsv41_mi50/ds4_gg_cpu.cpp 376-405 17060049c205c6ff
            iq_cpu_gate_up(f, gate, up, act + t0, nt - t0 < kMaxTok ? nt - t0 : kMaxTok, ff + t0, r0, r1, limit);
// @source src/dsv41_mi50/ds4_gg_cpu.cpp 407-425 cce91a8deffa7acb
}
using namespace strata::ds4;
namespace gg=strata::ds4::gguf;
constexpr int E=5120,FF=2304,Eh=E,FFh=FF,kWin=16,kEntMax=16;
struct Ent{int e=0,n=1,slot0=0,tok[2]={0,1};};
static void ensure(bool ok,const char* why){if(!ok){std::fprintf(stderr,"FAIL %s\n",why);std::exit(2);}}
struct Weights {
    std::vector<uint8_t> v;
    size_t off[3]{};
    Weights(const gg::IqCpu& fm,std::mt19937& rnd){
        off[1]=FF*fm.gu_row;off[2]=2*off[1];
        v.resize(off[2]+E*fm.d_row+4096);
        for(auto& c:v)c=uint8_t(rnd());
        for(size_t p=0;p<off[2];p+=fm.gu_row/20){
            const uint16_t scale=uint16_t(0x1000u|(rnd()&1023u));
            memcpy(v.data()+p,&scale,2);
        }
        for(size_t p=off[2];p<off[2]+E*fm.d_row;p+=110){
            const uint16_t scale=uint16_t(0x1400u|(rnd()&1023u));
            memcpy(v.data()+p+108,&scale,2);
        }
    }
};
constexpr int PAD=32;
struct Data {
    alignas(64) float c_xhd[2*FF+PAD],c_yd[2*E+PAD];
    alignas(64) uint8_t bytes[(kWin+2)*E*4+64];
    void poison(){memset(this,0xff,sizeof(*this));}
};
static void execute(Pool& pool,const gg::IqCpu& fm,Data& data,const Weights& l,int nt,int mode){
    Pool* pools[]={&pool};
    constexpr int tail17=2;
    const float lim=10.f;
    const Ent en{0,nt,0,{0,1}};
    uint8_t* aq=data.bytes;
    struct Span{float* p;float* data(){return p;}};
    Span c_xhd{data.c_xhd},c_yd{data.c_yd};
    auto x_act=[&](const Ent& e,int i){return aq+size_t(e.tok[i])*E*4;};
    auto mx_part_ptr=[](const Weights& w,int,int proj,int){return w.v.data()+w.off[proj];};
// @source src/dsv41_mi50/ds4_model.cu 11055-11065 5f24151cdb20ad84
#if 1
// @source src/dsv41_mi50/ds4_model.cu 11067-11082 282e1212d157f569
#if 1
            drain15::Scope::poll();
#endif
        };

    if(!mode){
// @source src/dsv41_mi50/ds4_model.cu 11111-11123 fea583bdbf0cf589

    }else{
            auto gate17 = [&](int j) {
                const int lo = j < 32 ? j * 48 : 1536 + (j - 32) * 24;
                gate_band(0, en, lo, lo + (j < 32 ? 48 : 24));
            };
            auto down17 = [&](int j) {
// @source src/dsv41_mi50/ds4_model.cu 11117-11122 498bb8be989d1c41
            };

        if(mode==1)iq_fuse17(pool,gate17,[&]{quant(en);},down17);
        else iq_pipeline(pool,1,64,96,gate17,[&](int){quant(en);},down17);
    }
}
static double median(std::vector<double> v){
    sort(v.begin(),v.end());return (v[v.size()/2]+v[(v.size()-1)/2])*0.5;
}
static void run(Pool& pool,int tg,int rounds,int calls,int copies,unsigned seed,int gap){
    std::mt19937 rnd(seed+tg);
    gg::IqCpu fm{tg,11,E,FF,15,15,size_t(tg==16?66:74)*20,990,20*292,9*292};
    std::vector<Weights> bank;
    for(int i=0;i<copies;i++)bank.emplace_back(fm,rnd);
    Data data,ref;
    std::vector<float> x(E);
    for(int nt:{1,2}){
        int exact=0;
        for(int i=0;i<=copies;i++){
            data.poison();
            for(int t=0;t<nt;t++){
                for(float& a:x)a=i==copies?0.f:float(int(rnd()%2001)-1000)/1100.f;
                gg::iq_cpu_quant(15,x.data(),E,data.bytes+t*E*4);
            }
            ref=data;
            auto& w=bank[i%copies];
            execute(pool,fm,ref,w,nt,0);
            for(int j=0;j<nt*E;j++)ensure(std::isfinite(ref.c_yd[j]),"unwritten/nonfinite y");
            for(int j=0;j<nt*FF;j++)ensure(std::isfinite(ref.c_xhd[j]),"unwritten/nonfinite h");
            for(int mode:{1,2}){
                Data tmp=data;execute(pool,fm,tmp,w,nt,mode);
                ensure(!memcmp(&tmp,&ref,sizeof(Data)),"bits of h, hq, y or guards");++exact;
            }
        }
        for(int t=0;t<nt;t++){
            for(float& a:x)a=float(int(rnd()%2001)-1000)/1000.f;
            gg::iq_cpu_quant(15,x.data(),E,data.bytes+t*E*4);
        }
        for(int mode:{1,2}){
            std::vector<double> a,b,order[2],sample[2];
            int wins=0;
            for(auto& v:sample)v.reserve(2*rounds*calls);
            std::array<unsigned char,sizeof(Data)> oracle;
            execute(pool,fm,data,bank[0],nt,0);memcpy(oracle.data(),&data,sizeof(Data));
            execute(pool,fm,data,bank[0],nt,mode);ensure(!memcmp(oracle.data(),&data,sizeof(Data)),"warm parity");
            for(int round=0;round<rounds;round++){
                double sum[2]={};
                for(int pos=0;pos<4;pos++){
                    const bool alt=(round&1)^int(pos==1||pos==2);
                    const int path=alt?mode:0;
                    double elapsed=0;
                    for(int i=0;i<calls;i++){
                        if(gap)std::this_thread::sleep_for(std::chrono::microseconds(gap));
                        const auto t0=std::chrono::steady_clock::now();
                        execute(pool,fm,data,bank[(i+round*calls)%copies],nt,path);
                        const auto dt=std::chrono::steady_clock::now()-t0;
                        const double one=std::chrono::duration<double,std::micro>(dt).count();
                        elapsed+=one;
                        sample[alt].push_back(one);
                    }
                    const double us=elapsed/calls;
                    if(!pos)memcpy(oracle.data(),&data,sizeof(Data));
                    else ensure(!memcmp(oracle.data(),&data,sizeof(Data)),"after timing");
                    (alt?b:a).push_back(us);sum[alt]+=us;
                }
                wins+=sum[1]<sum[0];
                order[round&1].push_back(100*(1-sum[1]/sum[0]));
            }
            for(auto& v:sample)std::sort(v.begin(),v.end());
            auto cut=(sample[0].size()*95+99)/100-1;
            printf("trial format=%d T=%d mode=%s parity=%d base_us=%.4f alt_us=%.4f saved_pct=%.3f abba_pct=%.3f baab_pct=%.3f wins=%d/%d base_p95=%.4f alt_p95=%.4f\n",
                   tg,nt,mode==1?"batch":"pipeline",exact,median(a),median(b),100*(1-median(b)/median(a)),
                   median(order[0]),median(order[1]),wins,rounds,sample[0][cut],sample[1][cut]);
            fflush(stdout);
        }
    }
}
int main(int argc,char** argv){
    int rounds=argc>1?atoi(argv[1]):8,calls=argc>2?atoi(argv[2]):24,copies=argc>3?atoi(argv[3]):16;
    unsigned seed=argc>4?unsigned(strtoul(argv[4],nullptr,10)):1214u;
    int gap=argc>5?atoi(argv[5]):0;
    ensure(argc<=6&&gap>=0&&gap<=10000&&rounds>=2&&rounds<=64&&!(rounds&1)&&calls>=1&&calls<=512&&copies>=1&&copies<=64,
           "expected even rounds 2..64 calls 1..512 copies 1..64 seed");
    ensure(!setenv("DS4_POOL_BATCH_DONE","1",1),"setenv");
    cpu_set_t allowed;
    ensure(!sched_getaffinity(0,sizeof(allowed),&allowed),"affinity");
    std::vector<int> cpus;
    for(int i=0;i<CPU_SETSIZE;i++)if(CPU_ISSET(i,&allowed))cpus.push_back(i);
    printf("cpufuse17s threads=16 available=%zu rounds=%d calls=%d copies=%d seed=%u spin_us=20000 mxcsr=%x gap_us=%d\n",
           cpus.size(),rounds,calls,copies,seed,_mm_getcsr(),gap);
    if(cpus.size()!=16)fprintf(stderr,"Use taskset with exactly 16 physical cores for performance testing.\n");
    int coordinator=cpus.front();
    if(cpus.size()==16)cpus.erase(cpus.begin());else cpus.clear();
    Pool pool(15,cpus,20000);
    if(!cpus.empty()){
        cpu_set_t core;CPU_ZERO(&core);CPU_SET(coordinator,&core);
        ensure(!sched_setaffinity(0,sizeof(core),&core),"pin coordinator");
    }
    for(int tg:{16,17})run(pool,tg,rounds,calls,copies,seed,gap);
    puts("PASS cpufuse17s cases=8");
}
