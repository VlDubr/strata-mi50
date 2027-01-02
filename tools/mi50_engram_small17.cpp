// Linux C++17. No model or filesystem input. One live production EgReader at a time.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ds4_engram_io.hpp"
#include <array>
#include <charconv>
#include <numeric>
#include <random>
#include <string_view>
#include <sys/resource.h>

using namespace strata::ds4;
using I = int64_t;
constexpr int width = 144, slots = 8192, bytes = width*slots, rounds = 6;
constexpr int sizes[] = {0,1,2,4,8,16,24,32,48,96,256};
constexpr int single = 11, dual = 7, cases = single+dual;
constexpr int pools[rounds][3] = {
    {16,32,64}, {64,32,16}, {32,64,16}, {16,64,32}, {64,16,32}, {32,16,64}
};

void require(bool ok, const char* stage) {
    if (!ok) {
        std::fprintf(stderr,"failed stage=%s\n",stage);
        std::_Exit(2);
    }
}

struct Table {
    int fd = memfd_create("egsmall17", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    uint8_t* src = nullptr;
    std::vector<unsigned char> resident;
    Table() {
        require(fd>=0, "memfd");
        std::vector<uint8_t> data(bytes);
        std::mt19937 rng(17011);
        for (auto& b : data) b = uint8_t(rng());
        require(write(fd,data.data(),bytes)==bytes, "prepare");
        require(!fcntl(fd,F_ADD_SEALS,F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_WRITE|F_SEAL_SEAL), "seal");
        src = static_cast<uint8_t*>(mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0));
        require(src!=MAP_FAILED && !std::memcmp(src,data.data(),bytes), "map");
        const auto page = sysconf(_SC_PAGESIZE);
        require(page>0, "page_size");
        resident.resize((bytes+page-1)/page);
        check();
    }
    void check() {
        require(!mincore(src,bytes,resident.data()) &&
                std::all_of(resident.begin(),resident.end(),[](auto b){return b&1;}), "residency");
    }
    ~Table() { munmap(src,bytes); close(fd); }
};

struct Batch {
    EgBatch b;
    std::array<std::array<uint8_t,width>,256> out{};
    void init(int n) {
        require(!b.live && b.left==0, "reuse");
        b.clear();
        b.reads.resize(n);
        b.ok.reserve(n);
        for (int j=0;j<n;++j) {
            auto& r=b.reads[j];
            r.file=0; r.n=width; r.dst=out[j].data();
        }
    }
    void prepare(int layer, int iter) {
        require(!b.live && b.left==0, "pending");
        for (size_t j=0;j<b.reads.size();++j) {
            // Disjoint halves for the two tables, no duplicate rows per batch.
            b.reads[j].off = width*(layer*4096 + ((iter*257 + j*41) & 4095));
            out[j].fill(0xa5);
        }
    }
    void verify(const Table& t, bool inject=false) {
        require(b.live && b.left==0 && b.ok.size()==b.reads.size(), "incomplete");
        for (size_t j=0;j<b.reads.size();++j) {
            bool good = !inject || j!=0;
            require(b.ok[j]==int(good), "status");
            if (good) require(!std::memcmp(t.src+b.reads[j].off,out[j].data(),width), "payload");
        }
        b.live=false;
    }
};

struct Usage {
    I user, system, voluntary, involuntary;
    static Usage sample(int who) {
        rusage r{};
        require(!getrusage(who,&r), "rusage");
        auto us=[](timeval t) {return I(t.tv_sec)*1000000+t.tv_usec;};
        return {us(r.ru_utime),us(r.ru_stime),r.ru_nvcsw,r.ru_nivcsw};
    }
    void add(Usage a, Usage b) {
        user+=b.user-a.user; system+=b.system-a.system;
        voluntary+=b.voluntary-a.voluntary; involuntary+=b.involuntary-a.involuntary;
    }
};

struct Stats {
    std::vector<I> total, submit, first, tail;
    I wall=0;
    Usage process{}, caller{};
    void reserve(size_t n) {
        total.reserve(n); submit.reserve(n); first.reserve(n); tail.reserve(n);
    }
    void report(int threads,int layers,int n,int pause) {
        const int step=eg_read_step17(n,threads,eg_wake_limit17(threads));
        const int jobs=(n+step-1)/step;
        const double count=total.size();
        auto pct=[](const std::vector<I>& v,size_t p) {
            return v[(v.size()*p+99)/100-1]*.001;
        };
        for (auto* values:{&total,&submit,&first,&tail}) std::sort(values->begin(),values->end());
        const I sum=std::accumulate(total.begin(),total.end(),I(0));
        const auto cpu=process.user+process.system, main=caller.user+caller.system;
        std::printf("{\"threads\":%d,\"layers\":%d,\"rows_each\":%d,\"pause_us\":%d,"
            "\"jobs_each\":%d,\"notify\":\"%s\",\"rounds\":%d,\"events\":%zu,"
            "\"p50_us\":%.3f,\"p95_us\":%.3f,\"p99_us\":%.3f,\"max_us\":%.3f,"
            "\"submit_p50_us\":%.3f,\"submit_p95_us\":%.3f,\"first_p95_us\":%.3f,\"tail_p95_us\":%.3f,"
            "\"sum_ms\":%.4f,\"wall_ms\":%.4f,\"user_ms\":%.3f,\"system_ms\":%.3f,"
            "\"cpu_ms\":%.3f,\"cpu_us_event\":%.3f,\"caller_us_event\":%.3f,"
            "\"worker_nvcsw_event\":%.4f,\"worker_nivcsw_event\":%.4f}\n",
            threads,layers,n,pause,jobs,!jobs?"none":jobs>=threads?"all":"one",rounds,total.size(),
            pct(total,50),pct(total,95),pct(total,99),pct(total,100),
            pct(submit,50),pct(submit,95),pct(first,95),pct(tail,95),
            sum*1e-6,wall*1e-6,process.user*.001,process.system*.001,cpu*.001,cpu/count,main/count,
            (process.voluntary-caller.voluntary)/count,(process.involuntary-caller.involuntary)/count);
    }
};

static void measure(EgReader& reader,Table& table,Stats& stats,int layers,int n,int pause,int reps,int round) {
    Batch a,b;
    a.init(n);
    if (layers==2) b.init(n);
    stats.reserve(rounds*reps);
    Usage p0{},c0{};
    I start=0;
    for (int i=-4;i<reps;++i) {
        if (i==0) {
            table.check();
            p0=Usage::sample(RUSAGE_SELF);
            c0=Usage::sample(RUSAGE_THREAD);
            start=now_ns();
        }
        int iter=round*reps+i+4;
        a.prepare(0,iter);
        if(layers==2)b.prepare(1,iter);
        if(pause)std::this_thread::sleep_for(std::chrono::microseconds(pause));
        const I t0=now_ns();
        reader.submit(a.b);
        if(layers==2)reader.submit(b.b);
        const I sent=now_ns();
        reader.wait(a.b);
        const I early=now_ns();
        if(layers==2)reader.wait(b.b);
        const I end=layers==1?early:now_ns();
        const I done=layers==1?a.b.t1.load():std::max(a.b.t1.load(),b.b.t1.load());
        require(t0<=done && done<=end, "time");
        a.verify(table);
        if(layers==2)b.verify(table);
        if(i>=0) {
            stats.total.push_back(end-t0);
            stats.submit.push_back(sent-t0);
            stats.first.push_back(early-t0);
            stats.tail.push_back(end-done);
        }
    }
    stats.wall+=now_ns()-start;
    stats.caller.add(c0,Usage::sample(RUSAGE_THREAD));
    stats.process.add(p0,Usage::sample(RUSAGE_SELF));
    table.check();
}

int main(int argc,char** argv) try {
    int reps=64;
    if(argc!=1) {
        require(argc==3 && std::string_view(argv[1])=="--iters","arguments");
        const char* end=argv[2]+std::strlen(argv[2]);
        auto rc=std::from_chars(argv[2],end,reps);
        require(rc.ec==std::errc{} && rc.ptr==end && reps>=1 && reps<=512,"iterations");
    }
    Table table;
    Stats result[3][cases][2];
    std::array<int,cases> order{};
    for(int round=0;round<rounds;++round) {
        if(!(round&1)) {
            std::iota(order.begin(),order.end(),0);
            std::mt19937 rng(8000+round);
            std::shuffle(order.begin(),order.end(),rng);
        } else std::reverse(order.begin(),order.end());
        for(int threads:pools[round]) {
            EgReader reader;
            reader.start({"/proc/self/fd/"+std::to_string(table.fd)},threads);
            require(reader.threads()==threads,"threads");
            Batch warm;
            warm.init(256);
            for(int j=0;j<12;++j) {
                warm.prepare(0,j);
                // A failed EOF read followed by a good reuse checks b.ok reset.
                if(j==0 || j==10)warm.b.reads[0].off=bytes;
                reader.submit(warm.b);
                reader.wait(warm.b);
                warm.verify(table,j==0 || j==10);
            }
            const int pool=threads==16?0:threads==32?1:2;
            for(int id:order)for(int mode=0;mode<2;++mode) {
                int paused=mode^((id+round)&1);
                measure(reader,table,result[pool][id][paused],id<single?1:2,sizes[id%single],
                        paused*300,reps,round);
            }
            reader.stop();
        }
    }
    for(int pool=0;pool<3;++pool)for(int id=0;id<cases;++id)for(int p=0;p<2;++p)
        result[pool][id][p].report(16<<pool,id<single?1:2,sizes[id%single],300*p);
    return 0;
} catch(...) { require(false,"exception"); return 2; }
