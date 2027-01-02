"""Host replay of the RTQ17 scratch contract and the actual pack arithmetic."""
from pathlib import Path
import tempfile,unittest,os,subprocess
SRC=Path(__file__).resolve().parents[1]/'engine/src/dsv41_mi50'
def part(s,a,b):
    i=s.index(a)
    return s[i:s.index(b,i)]
def source():
    def read(name): return (SRC/name).read_text(encoding='utf8')
    g=read('ds4_gguf.cu')
    h=read('ds4_gguf.cuh')
    k=read('ds4_kernels.cu')
    return (MAIN.replace('@STRUCT@', part(h,'struct RTQ17 {','\n#if'))
            .replace('@GG@',part(g,'int rtq17_mode()', 'bool try_wob17(')+
                     part(g,'static bool matches_rtq17(', 'void moe_gate_up('))
            .replace('@PACK@',part(k,'__device__ __forceinline__ void rtq17_pack','// The previous launch produced')))
MAIN=r"""
#include <cassert>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <initializer_list>
using cudaStream_t=int;
constexpr int kFmtMXFP4=2,kFmtGG=4;
namespace x3 {
struct Mat { int fmt=4,K=13,k=5120,n=2304; const void* raw=this; };
struct MvJob { Mat* m; const float* xf; float* y; size_t xf_cs=5120,y_cs=2304; int ncol=1; float* bias=nullptr;float alpha=1; };
struct ExpertLayout { int fmt=2,K[3]={17,17,11}; };
}
int expert_type(const x3::ExpertLayout& l,int i){return l.K[i];}
bool iq_q8k(){return std::getenv("DS4_IQ_Q8K")!=nullptr;}
struct Scratch {int8_t* xq;float* xd;int16_t* ms;};
int8_t q[10240];float d[320];int16_t ms[640];
Scratch sc{q,d,ms};
Scratch* scratch(int s){return s==1?&sc:nullptr;}
int runs=0,flush=0,fails=0;
bool ok=true;
namespace iq {
constexpr int kQ5_K=13,kIQ2_XS=17,kIQ2_XXS=16;
bool supported(int n){return n==11;}
struct MvJob {int8_t* q;float*d;int16_t* sums;};
bool mv(MvJob* b,int n,int s){
 assert(n==2&&s==1);++runs;
 for(int i=0;i<n;++i)assert(b[i].q==q&&b[i].d==d&&b[i].sums==ms);
 return ok;
}
}
void iq_job(iq::MvJob& b,const x3::MvJob&,int8_t* a,float* c,int16_t* e){b={a,c,e};}
void fail(const char*){++fails;}
void check(const char*){}
struct QuantItems{int n=0;};
void quant_add(QuantItems& it,const float*x,int ld,int rows,int dim,int8_t*a,float*b,int16_t*c){
 assert(x&&ld==5120&&dim==5120&&(rows==1||rows==2)&&a==q&&b==d&&c==ms);
 ++it.n;
}
void quant_flush(QuantItems& it,int s){assert(it.n==1&&s==1);++flush;}
@STRUCT@
@GG@
#define __device__
#define __forceinline__ inline
#define __float2int_rn nearbyintf
// Emulate each partner lane through a precomputed reduction tree.
float vals[32],maxima[6][32];
int sums[5][32],lane;
float __shfl_xor_sync(unsigned,float,int offset){return maxima[4-__builtin_ctz(offset)][lane^offset];}
int __shfl_xor_sync(unsigned,int,int offset){return sums[3-__builtin_ctz(offset)][lane^offset];}
@PACK@
void numeric(int n){
 for(int i=0;i<n;i+=32){
  float am=0;
  for(int j=0;j<32;j++){
   vals[j]=(i==0?0.f:i==32?float(j-16):float((i*37+j*137)%109-54)/17.f);
   am=std::max(am,maxima[0][j]=fabsf(vals[j]));
  }
  for(int z=0;z<5;z++)for(int j=0;j<32;j++)
    maxima[z+1][j]=std::max(maxima[z][j],maxima[z][j^(16>>z)]);
  float scale=am/127.f;
  int ref[2]={};
  for(int j=0;j<32;j++)ref[j/16]+=(sums[0][j]=am?int(nearbyintf(vals[j]/scale)):0);
  for(int z=0;z<4;z++)for(int j=0;j<32;j++)sums[z+1][j]=sums[z][j]+sums[z][j^(8>>z)];
  for(lane=0;lane<32;lane++)rtq17_pack(i+lane,vals[lane],q,d,ms);
  for(int j=0;j<32;j++)assert(q[i+j]==sums[0][j]);
  assert(d[i/32]==scale&&ms[i/16]==ref[0]&&ms[i/16+1]==ref[1]);
 }
}
int main(int argc,char**argv){
 assert(argc==2 && rtq17_mode()==atoi(argv[1]));
 if(!rtq17_mode())return 0;
 float x[10240]{},y[4608]{},z[4608]{};
 for(int t:{1,2}){
  numeric(t*5120);
  x3::Mat a,b;
  x3::MvJob g{&a,x,y},u{&b,x,z};g.ncol=u.ncol=t;
  x3::ExpertLayout l;
  auto prep=[&]{return prepare_rtq17(g,u,l,1);};
  auto r=prep();assert(r.x==x && r.rows==t);
  assert(!prepare_rtq17(g,u,l,0).x && !prepare_rtq17(g,u,l,2).x);
#define OFF(f,v) do{auto old=f;f=v;assert(!prep().x);f=old;}while(false)
  OFF(a.fmt,0);OFF(b.K,10);OFF(a.k,4096);OFF(b.n,2048);OFF(b.raw,nullptr);
  OFF(l.fmt,0);OFF(l.K[0],39);OFF(l.K[1],16);OFF(l.K[2],39);
  OFF(u.xf,x+1);OFF(g.xf_cs,0);OFF(u.y_cs,1);OFF(u.ncol,3);OFF(g.y,u.y);
  OFF(u.bias,x);OFF(g.alpha,0);OFF(sc.xq,nullptr);OFF(sc.xd,nullptr);OFF(sc.ms,nullptr);
  const int old=flush;
  assert(shared_rtq17(g,u,r,rtq17_mode()==2));
  assert(flush-old==(rtq17_mode()==1));
  std::memset(ms,0,sizeof(ms)); // w2 overwrites ms before the routed consumer
  assert(matches_rtq17(&r,&sc,x,5120,t,5120,1));
  assert(!matches_rtq17(nullptr,&sc,x,5120,t,5120,1));
  assert(!matches_rtq17(&r,&sc,x+1,5120,t,5120,1));
  assert(!matches_rtq17(&r,&sc,x,5120,3-t,5120,1));
  assert(!matches_rtq17(&r,&sc,x,4096,t,5120,1));
  assert(!matches_rtq17(&r,&sc,x,5120,t,5120,2));
  auto stale=sc;stale.xq++;
  assert(!matches_rtq17(&r,&stale,x,5120,t,5120,1));
  ok=false;assert(!shared_rtq17(g,u,r,true));ok=true;
 }
 assert(fails==2 && runs==4);
}
"""
class RTQ17Test(unittest.TestCase):
    def test_scratch(self):
        with tempfile.TemporaryDirectory() as d:
            exe=Path(d)/'rtq'
            flags=['-fsanitize=undefined','-fno-sanitize-recover=all'] if os.getenv('UBSAN') else []
            subprocess.run([os.environ.get('CXX','g++'),'-O2','-Wall','-Werror','-Wno-unknown-pragmas',
                            '-std=c++17',*flags,'-x','c++','-','-o',str(exe)],input=source(),text=True,check=True)
            for mode in ('','0','1','2','3','01'):
                for block in ('','DS4_IQ_Q8K','DS4_QUANT_SINGLE'):
                    env={k:v for k,v in os.environ.items() if not k.startswith('DS4_')}
                    env['DS4_MI50_RTQ17']=mode
                    if block: env[block]='1'
                    subprocess.run([exe,mode if not block and mode in ('1','2') else '0'],env=env,check=True)
if __name__=='__main__': unittest.main()
