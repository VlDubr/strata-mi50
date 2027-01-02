"""Generate the standalone gfx906 GU probe from the production-shape fat probe.

python3 tools/mi50_fat17gu.py > fat17gu.cu
See its first lines for build and run commands. To validate both full logs:
python3 tools/mi50_fat17gu.py --check gu1.log gu3.log
"""
import argparse
from pathlib import Path
import statistics
import sys


def generate():
    src = Path(__file__).with_name("mi50_fat17.cpp").read_text(encoding="utf-8")
    def section(start, end):
        pos = src.index(start)
        return src[pos:src.index(end, pos)]
    base = section("#define ROCBLAS_BETA_FEATURES_API", "void usage(")
    base = base.replace("std::vector<int> shapes{0, 1};", "std::vector<int> shapes{0};")
    # Keep the exact seed probe source, including the legacy defaults replaced in main.
    base = base.replace(section("constexpr int kDefaultN", "\n"), "constexpr int kDefaultN[] = {512,513,525,526,537,538,539,575,576,577,610,639,640,641,704,717,749,762,763,767,768,769,801,828,896,916,960,1023,1024};")
    return (HEAD + base + USAGE + section("std::string trim_copy(", "template <typename F>")
            + DEVICE + section("    HIP_CHECK(hipSetDevice(o.device));", "    std::vector<uint8_t> guard_scratch")
            + RUN)


HEAD = r"""// hipcc -O3 -std=c++17 --offload-arch=gfx906 -x hip fat17gu.cu -o fat17gu -lhipblas -lrocblas
// ./fat17gu 1 --seed 3389 >gu1.log & p1=$!
// ./fat17gu 3 --seed 7916 >gu3.log & p3=$!
// wait "$p1" && wait "$p3"
// GU only. Default 49..1024 inclusive, prefix inputs, reverse n and pair order for even seed.
// Override --n 49-64 --reps 9. Timings compare to hipBLAS, also at control n=1024.
// Only "exact" trials with 0 guard errors are usable. Mismatches expected near dispatch changes.
"""
USAGE = r"""void usage(const char* p) {
    std::printf("%s GPU --seed POSITIVE [--n LIST] [--reps ODD_3_TO_31]\n",p);
}
"""
DEVICE = r"""
bool has_id(const std::vector<int>& ids, int id) {
    return std::find(ids.begin(),ids.end(),id)!=ids.end();
}
// A failed reference, guard or standard is fatal. A numerical mismatch rejects only that candidate.
__global__ void compare17(const uint32_t* ref, const uint32_t* out, unsigned count, unsigned maxwords,
                          unsigned* flags, unsigned mismatch_flag) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned bad=0;
    if (i<maxwords+2*GUARD_WORDS) {
        if (i<GUARD_WORDS || i>=count+GUARD_WORDS) {
            if (ref[i]!=GUARD_WORD || out[i]!=GUARD_WORD) bad=1;
        } else {
            if ((ref[i]&0x7f800000u)==0x7f800000u) bad=2;
            if (out[i]!=ref[i]) bad|=mismatch_flag;
        }
    }
    if (bad) atomicOr(flags,bad);
}
__global__ void check_inputs17(const uint32_t* a, const uint32_t* b, unsigned aw, unsigned bw,
                               unsigned maxbw, unsigned* flags) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<GUARD_WORDS && (a[i]!=GUARD_WORD || a[aw+GUARD_WORDS+i]!=GUARD_WORD)) atomicOr(flags,1u);
    if (i<maxbw+2*GUARD_WORDS && (i<GUARD_WORDS || i>=bw+GUARD_WORDS) && b[i]!=GUARD_WORD)
        atomicOr(flags,1u);
}
int candidate17(int n) {
    if (n<=65) return -605559662; // 65 is a deliberate boundary test
    if (n<=192) return -605559664;
    if (n<=256) return -605559672;
    if ((n>=449 && n<=480) || (n>=705 && n<=768)) return -605559682;
    return -605559681;
}
} // namespace
int main(int argc, char** argv) {
    Options o = parse_options(argc, argv);
    if (!o.n_overridden) {
        o.nvals.clear();
        for (int n=49;n<=1024;++n) o.nvals.push_back(n);
    }
    if (o.shapes != std::vector<int>{0} || o.filter_solutions || o.check_only || o.warmups != 1 ||
        o.reps < 3 || o.reps > 31 || !(o.reps&1) || o.seed<=0) return 2;
    for (int n:o.nvals) if (n<49 || n>1024) return 2;
"""
RUN = r"""
    if (arch!="gfx906" || std::strcmp(rb_ver,"5.6.0.8d1ae90eff7") ||
        std::strcmp(hb_ver,"3.6.0") || prop.warpSize!=64) return 2;
    const auto& sp=kShapes[0];
    const int m=sp.m,k=sp.k,maxn=1024;
    const unsigned maxwords=m*maxn;
    auto ptr=[](DevBuf& d){return static_cast<char*>(d.base)+GUARD_BYTES;};
    DevBuf A(GUARD2_BYTES+2ull*m*k), Bsrc(GUARD2_BYTES+2ull*maxn*k), B(Bsrc.bytes);
    DevBuf R(GUARD2_BYTES+4ull*maxwords), C(R.bytes), D(sizeof(unsigned));
    for(bool weights:{true,false}) {
        DevBuf& d=weights?A:Bsrc;
        auto state=seed_for(weights,0,m,k,weights?0:maxn,o.seed);
        std::vector<uint16_t> h(d.bytes/2,0x5a5a);
        for(size_t j=GUARD_HALVES;j<h.size()-GUARD_HALVES;++j)h[j]=varied_f16(state);
        HIP_CHECK(hipMemcpy(d.base,h.data(),d.bytes,hipMemcpyHostToDevice));
    }
    const bool reverse=!(o.seed&1);
    if(reverse)std::reverse(o.nvals.begin(),o.nvals.end());
    unsigned exact=0,mismatch=0,missing=0;
    for(int n:o.nvals) {
        const int id=candidate17(n);
        const unsigned words=m*n;
        const size_t active=4ull*words;
        HIP_CHECK(hipMemsetAsync(B.base,GUARD_BYTE,B.bytes,stream));
        HIP_CHECK(hipMemcpyAsync(ptr(B),ptr(Bsrc),2ull*n*k,hipMemcpyDeviceToDevice,stream));
        HIP_CHECK(hipMemsetAsync(D.base,0,D.bytes,stream));
        auto list=[&](rocblas_int* ids,rocblas_int* len){
            return get_solutions(handles.roc,sp,n,ptr(A),ptr(B),ptr(C),k,k,m,ids,len);};
        rocblas_int count=0;
        ROC_CHECK_FATAL(list(nullptr,&count));
        if(count<=0)return 2;
        std::vector<int> ids(count);
        ROC_CHECK_FATAL(list(ids.data(),&count));
        if(count<=0 || size_t(count)>ids.size())return 2;
        ids.resize(count);
        if(!has_id(ids,id)){
            std::printf("trial n=%d id=%d status=missing\n",n,id);++missing;continue;
        }
        auto clear=[&](DevBuf& d,int fill) {
            HIP_CHECK(hipMemsetAsync(d.base,GUARD_BYTE,d.bytes,stream));
            HIP_CHECK(hipMemsetAsync(ptr(d),fill,active,stream));
        };
        auto hip=[&](DevBuf& d){return production_gemm(handles,sp,n,ptr(A),ptr(B),ptr(d),k,k,m);};
        auto standard=[&]{return roc_default_gemm(handles.roc,sp,n,ptr(A),ptr(B),ptr(C),k,k,m);};
        auto solution=[&]{return roc_solution_gemm(handles.roc,sp,n,ptr(A),ptr(B),ptr(C),k,k,m,id);};
        auto compare=[&](unsigned flag){
            compare17<<<(maxwords+2*GUARD_WORDS+255)/256,256,0,stream>>>(
                (const uint32_t*)R.base,(const uint32_t*)C.base,words,maxwords,(unsigned*)D.base,flag);
            HIP_CHECK(hipGetLastError());
        };
        clear(R,0xff);
        if(hip(R)!=kProdSuccess)return 2;
        clear(C,0xfe);
        if(standard()!=kRocSuccess)return 2;
        compare(4);
        clear(C,0xfe);
        if(solution()!=kRocSuccess)return 2;
        compare(8);
        std::vector<float> t[2];
        for(int r=0;r<o.reps;++r)for(int j=0;j<2;++j){
            int trial=j^int(reverse)^(r&1);
            clear(C,0xfe);
            HIP_CHECK(hipEventRecord(ev_start,stream));
            if(trial?solution()!=kRocSuccess:hip(C)!=kProdSuccess)return 2;
            HIP_CHECK(hipEventRecord(ev_stop,stream));
            compare(trial?8:4);
            HIP_CHECK(hipEventSynchronize(ev_stop));
            float ms=0;
            HIP_CHECK(hipEventElapsedTime(&ms,ev_start,ev_stop));
            if(!std::isfinite(ms) || ms<=0)return 2;
            t[trial].push_back(ms);
        }
        check_inputs17<<<(maxn*k/2+2*GUARD_WORDS+255)/256,256,0,stream>>>(
            (const uint32_t*)A.base,(const uint32_t*)B.base,m*k/2,n*k/2,maxn*k/2,(unsigned*)D.base);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
        unsigned status=0;
        HIP_CHECK(hipMemcpy(&status,D.base,sizeof(status),hipMemcpyDeviceToHost));
        if(status&7){
            std::fprintf(stderr,"fatal n=%d flags=%u\n",n,status);return 3;
        }
        if(status){
            ++mismatch;std::printf("trial n=%d id=%d status=mismatch flags=%u\n",n,id,status);
        }else{
            ++exact;
            for(auto& times:t)std::sort(times.begin(),times.end());
            auto b=t[0][o.reps/2],v=t[1][o.reps/2];
            std::printf("trial n=%d id=%d status=exact base=%.6f ms=%.6f saved_pct=%.3f blo=%.6f bhi=%.6f slo=%.6f shi=%.6f\n",
                        n,id,b,v,100*(1-v/b),t[0].front(),t[0].back(),t[1].front(),t[1].back());
        }
        std::fflush(stdout);
    }
    HIP_CHECK(hipEventDestroy(ev_start));
    HIP_CHECK(hipEventDestroy(ev_stop));
    HIP_CHECK(hipStreamDestroy(stream));
    std::printf("done cases=%zu exact=%u mismatch=%u missing=%u guards=0\n",o.nvals.size(),exact,mismatch,missing);
    return missing?4:0;
}
"""


def fields(line, tag):
    words = line.split()
    if not words or words[0] != tag:
        raise ValueError(f"expected {tag}, got {line[:64]}")
    values = dict(word.split("=", 1) for word in words[1:])
    if len(values) != len(words) - 1:
        raise ValueError(f"duplicate field in {tag}")
    return values


def read_log(path, gpu, seed):
    lines = path.read_text(encoding="utf-8").splitlines()
    ns = list(range(49, 1025))
    if len(lines) != len(ns) + 2:
        raise ValueError(f"{path}: expected a full 976-case run")
    meta = fields(lines[0], "meta")
    expected = dict(device=str(gpu), seed=str(seed), arch="gfx906", prod_api="hipblas",
                    hipblas="3.6.0", rocblas="5.6.0.8d1ae90eff7", shapes="gateup", reps="3",
                    warmups="1", check_only="0", n=",".join(map(str, ns)))
    for k, v in expected.items():
        if meta.get(k) != v:
            raise ValueError(f"{path}: unexpected {k}")
    if seed % 2 == 0:
        ns.reverse()
    saved = {}
    mismatches = 0
    for n, line in zip(ns, lines[1:-1]):
        row = fields(line, "trial")
        if int(row["n"]) != n:
            raise ValueError(f"{path}: expected n={n}")
        if row["status"] == "mismatch" and n > 64 and row.get("flags") == "8":
            mismatches += 1
            continue
        if row["status"] != "exact" or (n <= 64 and row["id"] != "-605559662"):
            raise ValueError(f"{path}: rejected GU at n={n}")
        base, ms = float(row["base"]), float(row["ms"])
        if not (0 < float(row["blo"]) <= base <= float(row["bhi"]) < float("inf") and
                0 < float(row["slo"]) <= ms <= float(row["shi"]) < float("inf")):
            raise ValueError(f"{path}: invalid timing at n={n}")
        delta = 100 * (1 - ms / base)
        if not abs(delta - float(row["saved_pct"])) < 0.002:
            raise ValueError(f"{path}: inconsistent delta at n={n}")
        if n <= 64:
            saved[n] = delta
    if fields(lines[-1], "done") != dict(cases="976", exact=str(len(ns) - mismatches),
                                         mismatch=str(mismatches), missing="0", guards="0"):
        raise ValueError(f"{path}: invalid totals or guard errors")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, nargs=2, metavar=("GPU1", "GPU3"))
    opts = parser.parse_args()
    if not opts.check:
        sys.stdout.write(generate())
        return
    try:
        runs = [read_log(path, gpu, seed) for path, gpu, seed in
                zip(opts.check, (1, 3), (3389, 7916))]
    except (OSError, KeyError, ValueError) as err:
        parser.error(str(err))
    for gpu, run in zip((1, 3), runs):
        print(f"GPU{gpu} 49..64 exact=16/16 guards=0 min={min(run.values()):+.2f}% "
              f"median={statistics.median(run.values()):+.2f}%")
    print("GU -605559662 time saved vs hipBLAS, GPU1/GPU3 (%)")
    for n in range(49, 65):
        print(f"{n} {runs[0][n]:+.2f} {runs[1][n]:+.2f}")


if __name__ == "__main__":
    main()
