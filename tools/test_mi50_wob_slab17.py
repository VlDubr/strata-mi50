#!/usr/bin/env python3
"""Check the real WO_A and WO_B slab gates, conversions and GEMM dispatch with host mocks."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

MODEL = (Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50/ds4_model.cu").read_text(encoding="utf-8")


def extract(first, after):
    i = MODEL.index(first)
    return MODEL[i:MODEL.index(after, i)]


def code():
    return (TEST.replace("@GATE@", extract("    static bool woa_slab17_rows(", "    // y[r][c]"))
            .replace("@GEMM@", extract("    bool gemm(Dev& d, Chunk& c,", "    // ---- the busy experts"))
            .replace("@DECIDE@", extract("        const int keep_woa17 =", "        // the attention in slabs"))
            .replace("@WO@", extract("            const int per = HQ / OG;", '            if (a0 == 0 && na == T) dump_sub(d, "ao"'))
            .replace("@POST@", extract("        hc_post_inplace(defer_wob17", "\n")))


TEST = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
using cudaStream_t = int;
using cublasStatus_t = int;
enum { CUBLAS_STATUS_SUCCESS, CUBLAS_OP_T, CUBLAS_OP_N, CUDA_R_16F, CUDA_R_32F,
       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP };
constexpr int A=768, D=5120, K=8192, H=4, NHL=64, HD=512, OG=8;
constexpr size_t MiB = 1u << 20;
alignas(256) static float q[96*MiB/4], acc[60*MiB/4], out[96*MiB/4];
alignas(256) static uint16_t w16[8*MiB];
alignas(256) static uint8_t raw[D*5632];
static int calls, casts, weights, T, fail, posted;
static bool grouped, reuse;
static int a_calls, a_decoded, a_error;
constexpr int HQ=32768, FF=2304;
alignas(256) static uint16_t fw[45*MiB/2], fx[10*MiB/2];
alignas(256) static float gu[18*MiB/4];
static uint16_t* tile(int i) {
    constexpr int stride=4096*1024;
    if(!reuse)return w16;
    return i<5 ? fw+stride*i : i<7 ? reinterpret_cast<uint16_t*>(gu)+stride*(i-5) : fx;
}
namespace x3 {
struct Mat {
    int k=::K, n=D, K=13, fmt=4, ld=5632;
    const void* raw=::raw;
};
void rows_f16(float* p,int ld,void* idx,int n,int k,uint16_t* dst,int s){
    assert(p==q+48*MiB/4 && !idx && k==::K && ld==k && s==7);
    assert(n==std::min(T-casts*A,A) && casts<4);
    uintptr_t base=grouped ? uintptr_t(acc)+size_t(casts)*A*k*2 : uintptr_t(q)+72*MiB;
    assert(uintptr_t(dst)==base);
    assert(calls==(grouped?0:casts*5));
    ++casts;
}
void reconstruct_rows(Mat,void*,bool,int){assert(false);}
Mat view(Mat,int,int){std::abort();}
}
namespace gg {
constexpr int kFmtGG=4;
namespace iq {constexpr int kQ5_K=13;}
x3::Mat view(x3::Mat m,int off,int n){
    assert(off==weights%5*1024 && n==1024);
    m.n=n;m.raw=raw+off*m.ld;return m;
}
void rows(x3::Mat m,void* dst,bool bf,int s){
    if(m.k==4096){
        int i=a_decoded%8;
        assert(m.raw==raw+i*1024*2816 && m.n==1024 && dst==tile(i) && !bf && s==7);
        assert(a_calls<=a_decoded && (!reuse || !casts));++a_decoded;return;
    }
    assert(m.raw==raw+weights%5*1024*m.ld && m.k==K && dst==w16 && !bf && s==7);
    assert(calls==weights*(grouped?4:1));++weights;
}
}
namespace strata::ds4 {bool dense_pfgemm_default(int,bool){return true;}}
int env_tri(const char*){return -1;}
bool defaults_026(){return false;}
bool strata_pf_gemm_f16_ld(...){return false;} // gfx906 has no wave32 WMMA
struct Dev {int st=7;};
struct Chunk {
    bool flow=true,borrow=false,lm=false;
    int C=3072,A=768,HQ=32768,OG=8,FF=2304,blas=1;
    void* own=::q;
    float *acc=::acc,*q=::q,*o=out,*oa=::q+48*MiB/4,*qr=nullptr,*kvr=nullptr;
    uint16_t *o16=(uint16_t*)::q,*oa16=(uint16_t*)::q+72*MiB/2,*w16=::w16,*x16=nullptr,*qr16=nullptr;
    size_t w16_elems=8*MiB;
    int h=1,a_post=2,a_comb=3;
    bool woa_refused17=false,wob_refused17=false;
    unsigned long long woa_slab17_calls=0,wob_slab17_calls=0;
    uint16_t *fat_w=fw,*fat_x=fx;
    float* fat_gu=gu;
    int fat_r=1024;
    bool fat_off=false;
    struct {
        bool enabled=true,handle=true,dense3=true;
        int stream=7;
        bool query(...){return false;}
        bool latent(...){std::abort();}
        bool fuse_engram(...){std::abort();}
        template<class... Ts> bool engram_product(Ts&&...){std::abort();}
    } fat17;
};
enum { HIPBLAS_STATUS_NOT_SUPPORTED=81, rocblas_status_success=0, rocblas_status_not_implemented=83,
       rocblas_operation_transpose, rocblas_operation_none, rocblas_datatype_f16_r, rocblas_datatype_f32_r,
       rocblas_gemm_algo_solution_index };
static int batches, indexed, refuse_a, refuse_b;
int cublasGemmStridedBatchedEx(int h,int ta,int tb,int m,int n,int k,const float* alpha,const void* w,int wt,int lda,
        size_t sa,const void* x,int xt,int ldx,int sb,const float* beta,float* y,int yt,int ldy,int sc,int count,
        int compute,int algo){
    int i=a_calls%8;
    assert(reuse && casts==a_calls/8 && i==(batches%2?5:0) && count==(i?2:5));
    assert(a_decoded==(casts?8:i+count));
    assert(h==1 && ta==CUBLAS_OP_T && tb==CUBLAS_OP_N && m==1024 && n==std::min(T-casts*A,A));
    assert(*alpha==1.f && *beta==0.f && wt==CUDA_R_16F && xt==wt && yt==CUDA_R_32F);
    assert(k==4096 && lda==4096 && ldx==HQ && ldy==8192 && w==tile(i));
    assert(compute==CUBLAS_COMPUTE_32F && algo==CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    assert(x==reinterpret_cast<uint16_t*>(q)+i*4096 && y==q+48*MiB/4+i*1024);
    assert(sa==1024u*4096 && sb==4096 && sc==1024);
    if(++batches==2 && refuse_a)return refuse_a;
    if(a_error>a_calls && a_error<=a_calls+count){a_calls=a_error;return 12;}
    a_calls+=count;
    return 0;
}
int rocblas_gemm_ex(int h,int ta,int tb,int m,int n,int k,const float* alpha,const void* w,int wt,int lda,
        const void* x,int xt,int ldx,const float* beta,float* y,int yt,int ldy,float* z,int zt,int ldz,
        int compute,int algo,int id,int flags){
    assert(grouped && calls==4*indexed && casts==4 && weights==indexed+1 && h==1);
    assert(ta==rocblas_operation_transpose && tb==rocblas_operation_none && m==1024 && n==T && k==K);
    assert(*alpha==1.f && *beta==0.f && wt==rocblas_datatype_f16_r && xt==wt && yt==rocblas_datatype_f32_r);
    assert(lda==K && ldx==K && ldy==D && w==w16 && x==acc && y==q+indexed*1024);
    assert(z==y && zt==yt && ldz==D && compute==yt && algo==rocblas_gemm_algo_solution_index);
    assert(id==-605559663 && !flags);
    if(++indexed==3 && refuse_b)return refuse_b;
    if(fail>calls && fail<=calls+4){calls=fail;return 13;}
    calls+=4;
    return 0;
}
int cublasGemmEx(int h,int ta,int tb,int m,int n,int k,const float* alpha,const void* w,int wt,int lda,
                 const void* x,int xt,int ldx,const float* beta,float* y,int yt,int ldy,int compute,int algo){
    if(k==4096){
        int i=a_calls%8, slab=a_calls/8;
        assert(casts==slab && (reuse?a_decoded>=std::min(8,a_calls+1):a_decoded==a_calls+1));
        assert(h==1 && ta==CUBLAS_OP_T && tb==CUBLAS_OP_N && m==1024 && n==std::min(T-slab*A,A));
        assert(*alpha==1.f && *beta==0.f && wt==CUDA_R_16F && xt==wt && yt==CUDA_R_32F);
        assert(lda==4096 && ldx==HQ && ldy==8192 && w==tile(i));
        assert(compute==CUBLAS_COMPUTE_32F && algo==CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        assert(x==reinterpret_cast<uint16_t*>(q)+i*4096 && y==q+48*MiB/4+i*1024);
        return ++a_calls==a_error ? 12 : 0;
    }
    int tile=grouped?calls/4:calls%5, slab=grouped?calls%4:calls/5;
    assert(casts==(grouped?4:slab+1) && weights==(grouped?tile+1:calls+1));
    assert(h==1 && ta==CUBLAS_OP_T && tb==CUBLAS_OP_N && m==1024 && k==K && n==std::min(T-slab*A,A));
    assert(*alpha==1.f && *beta==0.f && wt==CUDA_R_16F && xt==wt && yt==CUDA_R_32F && lda==K && ldx==K && ldy==D);
    assert(compute==CUBLAS_COMPUTE_32F && algo==CUBLAS_GEMM_DEFAULT_TENSOR_OP && w==w16);
    assert(uintptr_t(x)==(grouped?uintptr_t(acc)+size_t(slab)*A*K*2:uintptr_t(q)+72*MiB));
    assert(y==(grouped?q:acc)+slab*A*D+tile*1024);
    return ++calls==fail ? 13 : 0;
}
void hc_post_inplace(float* p,int h,int a,int b,int dim,int heads,int nr,int s){
    assert(p==(grouped?q:acc) && h==1 && a==2 && b==3 && dim==D && heads==H && nr==T && s==7);
    assert(calls==20 && weights==(grouped?5:20));++posted;
}
struct Model {
    struct {bool gguf=true;} pk;
    struct {bool glm5=false;int o_lora=1024;} g;
    struct {bool mtp=false;x3::Mat wo_b,wo_a[8];} l;
    Model(){for(int i=0;i<8;i++)l.wo_a[i]={4096,1024,13,4,2816,raw+i*1024*2816};}
    bool dump_s=false,dump_l=false;
    int nm=1;
@GATE@
@GEMM@
    bool forward(Chunk& c,std::string& err){
        Dev d;int s=d.st;
@DECIDE@
        for(int a0=0;a0<T;a0+=c.A){
            const int na=std::min(c.A,T-a0);
@WO@
        }
@POST@
        return true;
    }
};
int main(int argc,char** argv){
    assert(argc==3);
    Model m;Chunk c;
    int retain=std::atoi(argv[2]);
    for(int t=0;t<=4096;t++)assert(m.woa_slab17_ready(c,m.l.wo_a,t,7)==((t==3047||t==3049)?retain:0));
    if(retain){
#define REJECT(change) do {auto z=c; auto w=m.l; change; assert(!m.woa_slab17_ready(z,w.wo_a,3049,7));}while(0)
        REJECT(z.C--); REJECT(z.A--); REJECT(z.HQ--); REJECT(z.OG--); REJECT(z.FF--); REJECT(z.borrow=true);
        REJECT(z.lm=true); REJECT(z.flow=false); REJECT(z.own=nullptr); REJECT(z.fat17.enabled=false);
        REJECT(z.fat17.handle=false); REJECT(z.fat17.stream=8); REJECT(z.blas=0); REJECT(z.w16_elems--);
        REJECT(z.fat_r--); REJECT(z.fat_off=true); REJECT(z.fat_w=nullptr); REJECT(z.fat_gu=nullptr);
        REJECT(z.fat_x=nullptr); REJECT(z.o16++); REJECT(z.oa++); REJECT(z.fat_w++); REJECT(z.fat_gu++);
        REJECT(z.fat_x++); REJECT(z.o16=nullptr); REJECT(z.oa=nullptr);
        for(int i=0;i<8;i++){
            REJECT(w.wo_a[i].K--); REJECT(w.wo_a[i].fmt=0); REJECT(w.wo_a[i].ld++);
            REJECT(w.wo_a[i].k--); REJECT(w.wo_a[i].n++); REJECT(w.wo_a[i].raw=nullptr);
        }
#undef REJECT
    }
    int enabled=std::atoi(argv[1]);
    for(int t=0;t<=4096;t++)assert(m.wob_slab17_ready(c,m.l.wo_b,t,7)==((t==3047||t==3049)?enabled:0));
    if(enabled){
#define REJECT(change) do {auto z=c; auto w=m.l.wo_b; change; assert(!m.wob_slab17_ready(z,w,3049,7));}while(0)
        REJECT(z.C--); REJECT(z.A--); REJECT(z.HQ--); REJECT(z.OG--); REJECT(z.FF--); REJECT(z.borrow=true);
        REJECT(z.lm=true); REJECT(z.flow=false); REJECT(z.own=nullptr); REJECT(z.fat17.enabled=false);
        REJECT(z.fat17.handle=false); REJECT(z.fat17.stream=8); REJECT(z.blas=0); REJECT(z.w16_elems--);
        REJECT(z.acc=q+4096); REJECT(z.acc=out); REJECT(z.w16=(uint16_t*)q); REJECT(z.acc++);
        REJECT(z.o16++); REJECT(z.oa++); REJECT(w.k--); REJECT(w.n--); REJECT(w.fmt=0);
        REJECT(w.K--); REJECT(w.ld++); REJECT(w.raw=nullptr);
#undef REJECT
    }
    for(int t:{2979,3014,3045,3047,3049,3072})for(int variant=0;variant<7;variant++)for(int error:{0,1,13,20,-1,-8,-9,-32}){
        batches=indexed=0;T=t;fail=std::max(0,error);a_error=std::max(0,-error);a_calls=a_decoded=0;calls=casts=posted=weights=0;
        Model v;v.l.mtp=variant==1;v.pk.gguf=variant!=2;v.g.glm5=variant==3;
        v.dump_s=variant==4;v.dump_l=variant==5;v.nm=variant==6?2:1;
        grouped=enabled && !variant && (t==3049||t==3047);
        std::string err;
        reuse=retain && !variant && (t==3049||t==3047);
        auto before_a=c.woa_slab17_calls;
        auto before=c.wob_slab17_calls;
        assert(v.forward(c,err)==!error && posted==!error && err.empty()==!error);
        assert(c.wob_slab17_calls==before+(grouped&&!error));
        assert(c.woa_slab17_calls==before_a+(reuse && a_calls==32 && !a_error));
        if(!error)assert(a_calls==32 && a_decoded==(reuse?8:32));
        if(!error)assert(batches==(reuse && retain==2?8:0) && indexed==(grouped && enabled==2?5:0));
        if(a_error)assert(a_calls==a_error);
        if(fail)assert(calls==fail);
    }
    if(retain==2 && enabled==2){
        for(int which:{0,1})for(int hard:{0,1}){
            Chunk fresh;
            refuse_a=which?0:(hard?99:HIPBLAS_STATUS_NOT_SUPPORTED);
            refuse_b=which?(hard?100:rocblas_status_not_implemented):0;
            for(int run=0;run<2;run++){
                T=3047;
                a_error=fail=a_calls=a_decoded=calls=casts=posted=weights=batches=indexed=0;
                reuse=!fresh.woa_refused17;
                grouped=!fresh.wob_refused17;
                std::string err;
                assert(m.forward(fresh,err)==!hard && posted==!hard && err.empty()==!hard);
                assert(fresh.woa_refused17==(!which&&!hard) && fresh.wob_refused17==(which&&!hard));
                if(hard){
                    assert(which?(indexed==3 && calls==8):(batches==2 && a_calls==5));
                    break;
                }
                assert(batches==(which?8:run?0:2) && indexed==(!which?5:run?0:3));
                assert(calls==20 && a_calls==32 && a_decoded==(reuse?8:32));
            }
        }
    }
}
"""


class TestWobSlab17(unittest.TestCase):
    def test_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check"
            for version in (6, 5, None):
                flags = ["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906", "-DSTRATA_ROCBLAS_AVAILABLE",
                         "-DhipblasVersionMajor=3", f"-DhipblasVersionMinor={version}", "-DhipblasVersionPatch=0"]
                subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-fsanitize=undefined",
                                "-fno-sanitize-recover=all", *(flags if version else []), "-x", "c++", "-", "-o", exe],
                               input=code(), text=True, check=True)
                for flag in (None, "", "0", "1", "2", "01", "1 ", "3", "02"):
                    env = os.environ.copy()
                    env.pop("DS4_MI50_WOB_SLAB17", None)
                    if flag is not None:
                        env["DS4_MI50_WOB_SLAB17"] = flag
                    for woa in (None, "", "0", "1", "2", "01", "1 ", "3", "02"):
                        env.pop("DS4_MI50_WOA_SLAB17", None)
                        if woa is not None:
                            env["DS4_MI50_WOA_SLAB17"] = woa
                        subprocess.run([exe, (flag if version == 6 and flag in ("1","2") else "0"),
                                        (woa if version == 6 and woa in ("1","2") else "0")], env=env, check=True)


if __name__ == "__main__":
    unittest.main()
