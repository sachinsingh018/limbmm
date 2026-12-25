// The kernel. See README.md for how it works and what its limits are.
#include "limbmm.h"
#include <cuda_runtime.h>
#include <cstdio>
#define D __device__ __forceinline__
typedef int64_t i64; typedef uint64_t u64;
D i64 mws(int a,int b,i64 c){return (i64)a*b+c;} // written in C so the compiler fuses it into one IMAD.WIDE
// double -> two 27-bit limbs, scaled so the row's biggest exponent Em lands at 54 bits
D int2 cv(u64 u,int Em){int E=(int)(u>>52)&0x7ff;u64 m=E?(((u&0xfffffffffffffull)|0x10000000000000ull)<<1):0;int d=min(Em-E,63);
 m=(m+((1ull<<d)>>1))>>d;i64 s=(i64)u<0?-(i64)m:(i64)m;return make_int2((int)(s&0x7ffffff),(int)(s>>27));}
// exact 128-bit sum -> double, rounded once to nearest even
D double fin128(__int128 v,int EA,int EB){if(EA==2047||EB==2047)return __longlong_as_double(0x7ff8000000000000ll);if(v==0)return 0.0;
 u64 sg=v<0?0x8000000000000000ull:0;unsigned __int128 u=v<0?-(unsigned __int128)v:(unsigned __int128)v;u64 hi=u>>64;int z=hi?__clzll(hi):64+__clzll((u64)u);
 u<<=z;hi=u>>64;hi|=((u64)u!=0);int E=EA+EB-1002-z;if(E<=0)return __longlong_as_double(sg);
 u64 q=hi>>11;uint32_t r=(uint32_t)hi&0x7ff;u64 b=((u64)E<<52)+(q-0x10000000000000ull)+((r>0x400||(r==0x400&&(q&1)))?1:0);
 if(b>=0x7ff0000000000000ull)b=0x7ff0000000000000ull;return __longlong_as_double(b|sg);}

// One operand as the kernel sees it: rows (rs), the shared dimension k (ks), matrices (bs). kf: k is the tighter stride.
struct Op{const u64*p;i64 rs,ks,bs;int kf;};
struct Plan{Op a,b;double*c;i64 crs,ccs,cbs;double alpha,beta;int M,N,K,TR,TC,SK,P,NT,NI,NJ,tiles,smem,T,plain;};

// The output is cut into TR x TC tiles and k into slabs of SK. Each thread owns 4x4 outputs of one tile, and also loads
// its share of that tile. T > 0 fixes all three at compile time (sizes must divide evenly). ONE: all of k fits in one slab.
template<int T,bool ONE> __global__ void kern(Plan q){
 extern __shared__ int2 sml[];
 const int TR=T?T:q.TR,TC=T?T:q.TC,SK=T?T:q.SK,S=SK+1,TS=TR+TC,R=q.P*TS,W4=TC/4,AT=TR/4*W4,TM=q.NI*q.NJ,t=threadIdx.x,first=blockIdx.x*q.P;
 int*ex=(int*)(sml+R*S);
 const int p=t/AT,u=t%AT; const bool on=p<q.P&&first+p<q.tiles; // spare threads only help with the exponent scan
 const int z=min(first+p,q.tiles-1),m=z/TM,ri=z%TM/q.NJ*TR,cj=z%TM%q.NJ*TC,hr=T?T:min(TR,q.M-ri),hc=T?T:min(TC,q.N-cj);
 int2*sm=sml+p*TS*S;int*xe=ex+p*TS;
 // copy slab s of one operand into shared memory, walking its tighter stride first. Cells outside the matrix become 0.
 auto load=[&](const Op&o,int row0,int nr,int h,int off,int s){
  const u64*x=o.p+m*o.bs+row0*o.rs+s*o.ks;const bool kf=o.kf;const int L=kf?SK:nr,H=kf?nr:SK,da=AT/L,db=AT%L;int a=u/L,b=u%L;
  while(a<H){u64 v[8];int rr[8],cc[8];
#pragma unroll
   for(int g=0;g<8;g++){const int r=kf?a:b,c=kf?b:a;const bool in=a<H;rr[g]=in?r:-1;cc[g]=c;v[g]=0;if(in&&(T||(r<h&&s+c<q.K)))v[g]=x[r*o.rs+c*o.ks];a+=da;b+=db;if(b>=L){b-=L;a++;}}
#pragma unroll
   for(int g=0;g<8;g++)if(rr[g]>=0){int2*d=sm+(off+rr[g])*S+cc[g];if(ONE)*(u64*)d=v[g];else *d=cv(v[g],xe[off+rr[g]]);}}};
 auto both=[&](int s){load(q.a,ri,TR,hr,0,s);load(q.b,cj,TC,hc,TR,s);};
 if(ONE&&on)both(0);
 for(int i=t;i<R;i+=q.NT)ex[i]=0;
 __syncthreads();
 if(ONE){ // biggest exponent per row, from shared memory
  if(on){const int pc=SK/8;for(int j=u;j<TS*pc;j+=AT){const int r=j/pc;const int2*d=sm+r*S+j%pc*8;int x=0;
#pragma unroll
    for(int c=0;c<8;c++)x=max(x,d[c].y&0x7fffffff);
    atomicMax(&xe[r],x>>20);}}
  __syncthreads();
  if(on){const int dr=AT/SK,dc=AT%SK;int r=u/SK,c=u%SK;while(r<TS){
#pragma unroll
    for(int g=0;g<8;g++){if(r<TS){int2*d=sm+r*S+c;*d=cv(*(u64*)d,xe[r]);}r+=dr;c+=dc;if(c>=SK){c-=SK;r++;}}}}
 }else{ // the same from GPU memory, because k is longer than one slab
  if(q.a.kf||q.b.kf){const int lane=t&31; // one warp reads along each row
   for(int r=t>>5;r<R;r+=q.NT>>5){const int zz=min(first+r/TS,q.tiles-1),y=r%TS;const bool ia=y<TR;const Op&o=ia?q.a:q.b;const int row=ia?zz%TM/q.NJ*TR+y:zz%TM%q.NJ*TC+y-TR;
    if(!o.kf||row>=(ia?q.M:q.N))continue;
    const u64*d=o.p+zz/TM*o.bs+row*o.rs;int x=0;
    for(int c=lane;c<q.K;c+=128){int w[4];
#pragma unroll
     for(int g=0;g<4;g++)w[g]=c+32*g<q.K?((const int*)(d+(c+32*g)*o.ks))[1]&0x7fffffff:0;
     x=max(x,max(max(w[0],w[1]),max(w[2],w[3])));}
#pragma unroll
    for(int s=16;s;s>>=1)x=max(x,__shfl_xor_sync(0xffffffffu,x,s));
    if(lane==0)ex[r]=x>>20;}}
  auto scan=[&](const Op&o,int row0,int nr,int h,int off){ // neighbouring threads read neighbouring rows
   const int G=max(1,AT/nr);const u64*d=o.p+m*o.bs+row0*o.rs;
   for(int j=u<G*nr?u%nr:nr;j<h;j+=AT){int x=0;
    for(int c=u/nr;c<q.K;c+=4*G){int w[4];
#pragma unroll
     for(int g=0;g<4;g++)w[g]=c+G*g<q.K?((const int*)(d+j*o.rs+(c+G*g)*o.ks))[1]&0x7fffffff:0;
     x=max(x,max(max(w[0],w[1]),max(w[2],w[3])));}
    atomicMax(&xe[off+j],x>>20);}};
  if(on&&!q.a.kf)scan(q.a,ri,TR,hr,0);
  if(on&&!q.b.kf)scan(q.b,cj,TC,hc,TR);}
 __syncthreads();
 const int ti=u/W4*4,tj=u%W4*4; const int2*pa=sm+ti*S,*pb=sm+(TR+tj)*S;
 i64 c0[16],c1[16],c2[16]; for(int i=0;i<16;i++)c0[i]=c1[i]=c2[i]=0;
#pragma unroll 1
 for(int s=0;s<q.K;s+=SK){
  if(!ONE){if(on)both(s);__syncthreads();}
  if(on){const int kk=T?T:min(SK,(q.K-s+7)&~7);
#pragma unroll 1
   for(int k=0;k<kk;k+=8){
#pragma unroll
    for(int h=0;h<8;h++){int2 a[4],b[4];
#pragma unroll
     for(int i=0;i<4;i++){a[i]=pa[i*S+k+h];b[i]=pb[i*S+k+h];}
#pragma unroll
     for(int i=0;i<4;i++)
#pragma unroll
      for(int j=0;j<4;j++){int g=i*4+j;c0[g]=mws(a[i].x,b[j].x,c0[g]);c1[g]=mws(a[i].x,b[j].y,c1[g]);c1[g]=mws(a[i].y,b[j].x,c1[g]);c2[g]=mws(a[i].y,b[j].y,c2[g]);}}}}
  if(!ONE)__syncthreads();}
 if(on){double*c=q.c+m*q.cbs+(ri+ti)*q.crs+(cj+tj)*q.ccs;
#pragma unroll
  for(int g=0;g<16;g++){const int i=g>>2,j=g&3;if(ti+i<hr&&tj+j<hc){__int128 v=(__int128)c0[g]+((__int128)c1[g]<<27)+((__int128)c2[g]<<54);
   double w=fin128(v,xe[ti+i],xe[TR+tj+j]);double*d=c+i*q.crs+j*q.ccs;
   if(!q.plain)w=q.beta==0?q.alpha*w:fma(q.alpha,w,q.beta**d); // the only FP64 math, skipped when alpha=1 and beta=0
   *d=w;}}}}
// C = beta*C, for when there is nothing to multiply
__global__ void scal(double*c,i64 rs,i64 cs,i64 bs,int M,int N,i64 batch,double beta){for(i64 i=blockIdx.x*(i64)blockDim.x+threadIdx.x;i<batch*M*N;i+=(i64)gridDim.x*blockDim.x){
 double*d=c+i/((i64)M*N)*bs+i%((i64)M*N)/N*rs+i%N*cs;*d=beta==0?0.0:beta**d;}}

static thread_local char err[200]="";static thread_local int force_mode=0;
static int fail(int code,const char*what){snprintf(err,sizeof err,"%s",what);return code;}
#define TRY(x) do{cudaError_t e_=(x);if(e_!=cudaSuccess){snprintf(err,sizeof err,"CUDA: %s",cudaGetErrorString(e_));return 100+(int)e_;}}while(0)
static int cdiv(int a,int b){return (a+b-1)/b;} static int up(int a,int m){return cdiv(a,m)*m;}
static const int MAXSM=100000;
static void make_plan(Plan&q){const int M=q.M,N=q.N,K=q.K;
 // exact tile sizes have faster kernels
 q.T=force_mode==1?0:M%64==0&&N%64==0&&K%64==0?64:M%32==0&&N%32==0&&K%32==0?32:M%48==0&&N%48==0&&K%48==0?48:M==16&&N==16&&K==16?16:0;
 if(q.T){q.TR=q.TC=q.SK=q.T;q.P=q.T==16?4:q.T==48?2:1;}
 else{q.TR=up(cdiv(M,cdiv(M,64)),4);q.TC=up(cdiv(N,cdiv(N,64)),4);q.SK=up(cdiv(K,cdiv(K,64)),8);
  const int at=q.TR*q.TC/16,row=(q.SK+1)*8+4;int best=1;double be=0;
  for(int p=1;p<=32;p++){int nt=up(p*at,32);if(p>1&&(nt>256||p*(q.TR+q.TC)*row>MAXSM))break;double e=(double)p*at/nt;if(nt<64)e*=0.97;if(e>be+0.03){be=e;best=p;}}
  if(at==144&&2*(q.TR+q.TC)*row<=MAXSM)best=2;else if(at>=64)best=1; // measured on an L4
  q.P=best;}
 q.NI=cdiv(M,q.TR);q.NJ=cdiv(N,q.TC);q.NT=up(q.P*(q.TR*q.TC/16),32);q.smem=q.P*(q.TR+q.TC)*((q.SK+1)*8+4);}
static int launch(const Plan&q,cudaStream_t st){
 int dev,cap;TRY(cudaGetDevice(&dev));TRY(cudaDeviceGetAttribute(&cap,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev));
 if(cap<MAXSM)return fail(2,"this GPU has too little shared memory per block (limbmm needs an Ampere GPU or newer)");
 auto go=[&](auto*f)->int{TRY(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,MAXSM)); // the same value every time, so threads cannot disturb each other
  f<<<cdiv(q.tiles,q.P),q.NT,q.smem,st>>>(q);TRY(cudaGetLastError());return 0;};
 const bool one=q.K<=q.SK;
 switch(q.T){case 64:return one?go(kern<64,true>):go(kern<64,false>);case 32:return one?go(kern<32,true>):go(kern<32,false>);
  case 48:return one?go(kern<48,true>):go(kern<48,false>);case 16:return go(kern<16,true>);default:return one?go(kern<0,true>):go(kern<0,false>);}}
static int run(int M,int N,int K,double alpha,const double*A,i64 ars,i64 acs,i64 abs_,const double*B,i64 brs,i64 bcs,i64 bbs,double beta,double*C,i64 crs,i64 ccs,i64 cbs,i64 batch,cudaStream_t st){
 if(K==0||alpha==0){if(beta!=1){i64 n=batch*M*N,blocks=(n+255)/256;scal<<<(int)(blocks<65536?blocks:65536),256,0,st>>>(C,crs,ccs,cbs,M,N,batch,beta);TRY(cudaGetLastError());}return 0;}
 auto mag=[](i64 x){return x<0?-x:x;};
 for(int k0=0;k0<K;k0+=256){ // longer sums run in pieces of 256, so the 64-bit running totals cannot overflow
  Plan q{};q.M=M;q.N=N;q.K=K-k0<256?K-k0:256;make_plan(q);
  q.crs=crs;q.ccs=ccs;q.cbs=cbs;q.alpha=alpha;q.beta=k0?1.0:beta;q.plain=q.alpha==1&&q.beta==0;
  const i64 per=(i64)q.NI*q.NJ,step=per>(1<<28)?1:(1<<28)/per;
  for(i64 b0=0;b0<batch;b0+=step){const i64 n=batch-b0<step?batch-b0:step;
   q.a=Op{(const u64*)(A+b0*abs_+k0*acs),ars,acs,abs_,mag(acs)<=mag(ars)};q.b=Op{(const u64*)(B+b0*bbs+k0*brs),bcs,brs,bbs,mag(brs)<=mag(bcs)};q.c=C+b0*cbs;q.tiles=(int)(n*per);
   if(int e=launch(q,st))return e;}}
 return 0;}
struct View{const double*p;i64 n[3],s[3];}; // sizes and strides: batch, row, column
static i64 absl(i64 x){return x<0?-x:x;}
static void range(const View&v,const double*&lo,const double*&hi){lo=hi=v.p;for(int i=0;i<3;i++){i64 e=(v.n[i]-1)*v.s[i];(e<0?lo:hi)+=e;}}
// true if two cells of v could share an address (sorted by stride, each step must clear everything below it)
static bool self_overlap(View v){for(int i=0;i<3;i++)for(int j=i+1;j<3;j++)if(absl(v.s[j])<absl(v.s[i])){i64 t=v.s[i];v.s[i]=v.s[j];v.s[j]=t;t=v.n[i];v.n[i]=v.n[j];v.n[j]=t;}
 i64 span=0;for(int i=0;i<3;i++)if(v.n[i]>1){if(absl(v.s[i])<=span)return true;span+=(v.n[i]-1)*absl(v.s[i]);}return false;}
// 0: no shared cell. 1: shared cells. 2: the address ranges cross and the strides differ, so we cannot tell.
static int overlap(View c,View x){const double*a,*b,*d,*e;range(c,a,b);range(x,d,e);if(b<d||e<a)return 0;
 for(int i=0;i<3;i++){if(c.n[i]==1)c.s[i]=x.s[i];else if(x.n[i]==1)x.s[i]=c.s[i];if(c.s[i]!=x.s[i])return 2;}
 {View g=c;for(int i=0;i<3;i++){if(c.n[i]==1&&x.n[i]==1)c.s[i]=x.s[i]=0;g.s[i]=c.s[i];g.n[i]=c.s[i]&&x.n[i]>c.n[i]?x.n[i]:c.n[i];}if(self_overlap(g))return 2;} // not a clean grid
 if(((intptr_t)x.p-(intptr_t)c.p)%8)return 1;
 int o[3]={0,1,2};for(int i=0;i<3;i++)for(int j=i+1;j<3;j++)if(absl(c.s[o[j]])>absl(c.s[o[i]])){int t=o[i];o[i]=o[j];o[j]=t;}
 // same grid: look for steps d with x + d*s = c, walking the biggest stride first (two candidates per level)
 const i64 off=((intptr_t)c.p-(intptr_t)x.p)/8;for(int m=0;m<4;m++){i64 r=off;bool in=true;for(int l=0;l<3&&in;l++){int i=o[l];i64 s=c.s[i],k=0;
   if(s){k=r/s;if(l<2&&(m>>l&1)&&r%s)k+=((r<0)!=(s<0))?-1:1;}r-=k*s;in=k<x.n[i]&&k>-c.n[i];}if(in&&r==0)return 1;}
 return 0;}
extern "C" int limbmm_dgemm(int M,int N,int K,double alpha,const double*A,int64_t ars,int64_t acs,int64_t abs_,const double*B,int64_t brs,int64_t bcs,int64_t bbs,double beta,double*C,int64_t crs,int64_t ccs,int64_t cbs,int64_t batch,int device,void*stream){
 if(M<0||N<0||K<0||batch<0)return fail(1,"sizes must not be negative");
 if(M==0||N==0||batch==0)return 0;
 if(M>(1<<20)||N>(1<<20))return fail(1,"M and N must be at most 1048576");
 if(!C||(K&&alpha!=0&&(!A||!B)))return fail(1,"null pointer");
 if(batch>(((i64)1)<<62)/((i64)M*N))return fail(1,"batch is too large");
 const View vc{C,{batch,M,N},{cbs,crs,ccs}};
 if(self_overlap(vc))return fail(1,"out has cells that share memory (for example an expanded tensor)");
 if(K&&alpha!=0){int o=overlap(vc,View{A,{batch,M,K},{abs_,ars,acs}}),p=overlap(vc,View{B,{batch,K,N},{bbs,brs,bcs}});
  if(o==1||p==1)return fail(1,"out overlaps an input");
  if(o||p)return fail(1,"out may overlap an input (same memory range, different layout). Use a separate out");}
 int old;TRY(cudaGetDevice(&old));if(old!=device)TRY(cudaSetDevice(device));
 int e=run(M,N,K,alpha,A,ars,acs,abs_,B,brs,bcs,bbs,beta,C,crs,ccs,cbs,batch,(cudaStream_t)stream);
 if(old!=device)cudaSetDevice(old);return e;}
extern "C" const char*limbmm_error(void){return err;}
extern "C" void limbmm_force(int mode){force_mode=mode;}
