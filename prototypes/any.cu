// any.cu : batched FP64-quality matrix multiply for ANY size with K<=256, integer math only.
// C[i][j] = sum_k A[i][k]*B[j][k]. A is MxK, B is NxK (rows of B^T), C is MxN, all row-major and packed back to back.
// The output is cut into TRxTC tiles chosen when it runs (multiples of 4, at most 64). Each thread owns 4x4 outputs.
// Limits: K<=256, subnormal inputs count as 0, tiny results flush to 0, a row holding Inf or NaN gives NaN.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <stdint.h>
#define D __device__ __forceinline__
D int64_t mws(int a,int b,int64_t c){return (int64_t)a*b+c;}
// double -> two 27-bit limbs, scaled so the row's biggest exponent Em lands at 54 bits
D int2 cv(uint64_t u,int Em){int E=(int)(u>>52)&0x7ff;uint64_t m=E?(((u&0xfffffffffffffull)|0x10000000000000ull)<<1):0;int d=min(Em-E,63);
 m=(m+((1ull<<d)>>1))>>d;int64_t s=(int64_t)u<0?-(int64_t)m:(int64_t)m;return make_int2((int)(s&0x7ffffff),(int)(s>>27));}
// exact 128-bit sum -> double, rounded once to nearest even
D double fin128(__int128 v,int EA,int EB){if(EA==2047||EB==2047)return __longlong_as_double(0x7ff8000000000000ll);if(v==0)return 0.0;
 uint64_t sg=v<0?0x8000000000000000ull:0;unsigned __int128 u=v<0?-(unsigned __int128)v:(unsigned __int128)v;uint64_t hi=u>>64;int z=hi?__clzll(hi):64+__clzll((uint64_t)u);
 u<<=z;hi=u>>64;hi|=((uint64_t)u!=0);int E=EA+EB-1002-z;if(E<=0)return __longlong_as_double(sg);
 uint64_t q=hi>>11;uint32_t r=(uint32_t)hi&0x7ff;uint64_t b=((uint64_t)E<<52)+(q-0x10000000000000ull)+((r>0x400||(r==0x400&&(q&1)))?1:0);
 if(b>=0x7ff0000000000000ull)b=0x7ff0000000000000ull;return __longlong_as_double(b|sg);}


struct Plan{int M,N,K,TR,TC,SK,P,NT,NI,NJ,tiles,smem;};
static int cdiv(int a,int b){return (a+b-1)/b;} static int up(int a,int m){return cdiv(a,m)*m;}
// pick tile size, tiles per GPU block (P) and threads per block (NT). ni, nj, pp force a choice (0 = automatic).
static Plan plan(int M,int N,int K,int B,int ni=0,int nj=0,int pp=0){Plan q;q.M=M;q.N=N;q.K=K;
 q.TR=up(cdiv(M,ni?ni:cdiv(M,64)),4);q.TC=up(cdiv(N,nj?nj:cdiv(N,64)),4);q.NI=cdiv(M,q.TR);q.NJ=cdiv(N,q.TC);q.SK=up(cdiv(K,cdiv(K,64)),8);q.tiles=B*q.NI*q.NJ;
 int at=q.TR*q.TC/16,row=(q.SK+1)*8+4,best=1;double be=0;
 for(int p=1;p<=32;p++){int nt=up(p*at,32);if(p>1&&(nt>256||p*(q.TR+q.TC)*row>100000))break;double e=(double)p*at/nt;if(nt<64)e*=0.97;if(e>be+0.03){be=e;best=p;}}
 if(at==144&&2*(q.TR+q.TC)*row<=100000)best=2;else if(at>=64)best=1; // measured on an L4
 q.P=pp?pp:best;q.NT=up(q.P*at,32);q.smem=q.P*(q.TR+q.TC)*row;return q;}
template<bool ONE> __global__ void gemm_any(const double*A,const double*B,double*C,Plan q){
 extern __shared__ int2 sml[];
 const int S=q.SK+1,TS=q.TR+q.TC,R=q.P*TS,W4=q.TC/4,AT=q.TR/4*W4,TM=q.NI*q.NJ,t=threadIdx.x,first=blockIdx.x*q.P;
 int*ex=(int*)(sml+R*S);
 const int p=t/AT,u=t%AT; const bool on=p<q.P; // threads past the last tile only help with the exponent scan
 const int z=min(first+p,q.tiles-1),m=z/TM,ri=z%TM/q.NJ*q.TR,cj=z%TM%q.NJ*q.TC,hr=min(q.TR,q.M-ri),hc=min(q.TC,q.N-cj);
 const uint64_t*a0=(const uint64_t*)A+((size_t)m*q.M+ri)*q.K,*b0=(const uint64_t*)B+((size_t)m*q.N+cj)*q.K;
 int2*sm=sml+p*TS*S;int*xe=ex+p*TS;
 const int r0=u/q.SK,cs=u%q.SK,dr=AT/q.SK,dc=AT%q.SK;
 // copy one K-slab of this thread's tile into shared memory. Cells outside the matrix become 0.
 auto load=[&](int s){int r=r0,c=cs;
  while(r<TS){uint64_t v[8];int rr[8],cc[8];
#pragma unroll
   for(int g=0;g<8;g++){rr[g]=r;cc[g]=c;const bool ia=r<q.TR;const int y=ia?r:r-q.TR;v[g]=0;if(r<TS&&y<(ia?hr:hc)&&s+c<q.K)v[g]=(ia?a0:b0)[(size_t)y*q.K+s+c];r+=dr;c+=dc;if(c>=q.SK){c-=q.SK;r++;}}
#pragma unroll
   for(int g=0;g<8;g++)if(rr[g]<TS){int2*d=sm+rr[g]*S+cc[g];if(ONE)*(uint64_t*)d=v[g];else *d=cv(v[g],xe[rr[g]]);}}};
 if(ONE){
  if(on)load(0); for(int i=t;i<R;i+=q.NT)ex[i]=0;
  __syncthreads();
  if(on){const int pc=q.SK/8;for(int j=u;j<TS*pc;j+=AT){const int r=j/pc;const int2*d=sm+r*S+j%pc*8;int x=0;
#pragma unroll
    for(int c=0;c<8;c++)x=max(x,d[c].y&0x7fffffff);
    atomicMax(&xe[r],x>>20);}}
  __syncthreads();
  if(on){int r=r0,c=cs;while(r<TS){
#pragma unroll
    for(int g=0;g<8;g++){if(r<TS){int2*d=sm+r*S+c;*d=cv(*(uint64_t*)d,xe[r]);}r+=dr;c+=dc;if(c>=q.SK){c-=q.SK;r++;}}}}
 }else{const int lane=t&31;
  for(int r=t>>5;r<R;r+=q.NT>>5){const int zz=min(first+r/TS,q.tiles-1),mm=zz/TM,y=r%TS;const bool ia=y<q.TR;const int row=ia?zz%TM/q.NJ*q.TR+y:zz%TM%q.NJ*q.TC+y-q.TR,lim=ia?q.M:q.N;int x=0;
   if(row<lim){const int*d=(const int*)((ia?A:B)+((size_t)mm*lim+row)*q.K)+1;
    for(int c=lane;c<q.K;c+=128){int w0=d[2*c],w1=0,w2=0,w3=0;if(c+32<q.K)w1=d[2*c+64];if(c+64<q.K)w2=d[2*c+128];if(c+96<q.K)w3=d[2*c+192];
     x=max(max(x,w0&0x7fffffff),max(w1&0x7fffffff,max(w2&0x7fffffff,w3&0x7fffffff)));}}
#pragma unroll
   for(int s=16;s;s>>=1)x=max(x,__shfl_xor_sync(0xffffffffu,x,s));
   if(lane==0)ex[r]=x>>20;}}
 __syncthreads();
 const int ti=u/W4*4,tj=u%W4*4; const int2*pa=sm+ti*S,*pb=sm+(q.TR+tj)*S;
 int64_t c0[16],c1[16],c2[16]; for(int i=0;i<16;i++)c0[i]=c1[i]=c2[i]=0;
#pragma unroll 1
 for(int s=0;s<q.K;s+=q.SK){
  if(!ONE){if(on)load(s);__syncthreads();}
  if(on){const int kk=min(q.SK,(q.K-s+7)&~7);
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
 if(on){double*c=C+(size_t)m*q.M*q.N+(size_t)(ri+ti)*q.N+cj+tj;
#pragma unroll
  for(int g=0;g<16;g++){const int i=g>>2,j=g&3;if(ti+i<hr&&tj+j<hc){__int128 v=(__int128)c0[g]+((__int128)c1[g]<<27)+((__int128)c2[g]<<54);c[i*q.N+j]=fin128(v,xe[ti+i],xe[q.TR+tj+j]);}}}}

#define CK(x) do{cudaError_t e_=(x);if(e_!=cudaSuccess){printf("CUDA error line %d: %s\n",__LINE__,cudaGetErrorString(e_));exit(1);}}while(0)
#define CB(x) do{cublasStatus_t e_=(x);if(e_!=CUBLAS_STATUS_SUCCESS){printf("cuBLAS error line %d: %d\n",__LINE__,(int)e_);exit(1);}}while(0)
template<class F> double ms(F f,int reps){cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));f();f();CK(cudaDeviceSynchronize());std::vector<float>v;
 for(int i=0;i<reps;i++){CK(cudaEventRecord(a));f();CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));float t;CK(cudaEventElapsedTime(&t,a,b));v.push_back(t);}std::sort(v.begin(),v.end());return v[reps/2];} // median
// exact-ish reference (double-double) for one output
static void ref(const double*x,const double*y,int K,double&s,double&c){s=c=0;for(int k=0;k<K;k++){double p=x[k]*y[k],q=std::fma(x[k],y[k],-p),z=s+p,bb=z-s;c+=((s-(z-bb))+(p-bb))+q;s=z;}}
struct Buf{double*p;Buf(size_t n){CK(cudaMalloc(&p,n*8));}~Buf(){cudaFree(p);}};
static void run(const double*a,const double*b,double*c,const Plan&q){auto go=[&](auto*f){CK(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,q.smem));f<<<cdiv(q.tiles,q.P),q.NT,q.smem>>>(a,b,c,q);CK(cudaGetLastError());};
 if(q.K<=q.SK)go(gemm_any<true>);else go(gemm_any<false>);}
static cublasHandle_t H;
static void race(const char*tag,int M,int N,int K,int B,const char*where,int ni=0,int pp=0){bool ours=!strcmp(tag,"ours");
 size_t NA=(size_t)B*M*K,NB=(size_t)B*N*K,NC=(size_t)B*M*N,ua=std::min<size_t>(NA,(size_t)16*M*K),ub=std::min<size_t>(NB,(size_t)16*N*K);std::vector<double>A(NA),X(NB),C(NC);std::mt19937_64 R(3);std::normal_distribution<double>G;
 for(size_t i=0;i<NA;i++)A[i]=i<ua?G(R):A[i-ua];for(size_t i=0;i<NB;i++)X[i]=i<ub?G(R):X[i-ub];
 Buf a(NA),b(NB),c(NC);CK(cudaMemcpy(a.p,A.data(),NA*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(b.p,X.data(),NB*8,cudaMemcpyHostToDevice));CK(cudaMemset(c.p,0,NC*8));
 Plan q=plan(M,N,K,B,ni,ni,pp);double one=1,zero=0,t=ours?ms([&]{run(a.p,b.p,c.p,q);},15):ms([&]{CB(cublasDgemmStridedBatched(H,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&one,b.p,K,(long long)N*K,a.p,K,(long long)M*K,&zero,c.p,N,(long long)M*N,B));},15);
 CK(cudaMemcpy(C.data(),c.p,NC*8,cudaMemcpyDeviceToHost));double e2=0,d2=0;for(int m:{0,B-1})for(int i=0;i<M;i++)for(int j=0;j<N;j++){double s,g;ref(&A[((size_t)m*M+i)*K],&X[((size_t)m*N+j)*K],K,s,g);double e=(C[((size_t)m*M+i)*N+j]-s)-g;e2+=e*e;d2+=(s+g)*(s+g);}
 printf("%s|%dx%dx%d|%dx%d P%d NT%d|%s|%d|%.4f|%.4f|%.1e\n",tag,M,N,K,ours?q.TR:0,ours?q.TC:0,ours?q.P:0,ours?q.NT:0,where,B,t,2.0*B*M*N*K/(t*1e9),sqrt(e2/d2));fflush(stdout);}
static void both(const char*tag,int n,int ni=0,int pp=0){int big=(int)(4096.0*4096/n/n);race(tag,n,n,n,std::max(big/24,1),"L2",ni,pp);race(tag,n,n,n,big,"dram",ni,pp);}
static long fails=0;
// nasty inputs: huge spread of row sizes, wide spread inside rows, zeros, one Inf, one NaN, guard cells after the output
static void odd(int M,int N,int K,int B,int ni=0,int pp=0){size_t NA=(size_t)B*M*K,NB=(size_t)B*N*K,NC=(size_t)B*M*N;std::vector<double>A(NA),X(NB),C(NC+64,12345.);std::mt19937_64 R(M*7919+N*104729+K);std::normal_distribution<double>G;
 for(int s=0;s<2;s++){auto&Y=s?X:A;int rows=B*(s?N:M);for(int r=0;r<rows;r++){int e=(int)(R()%600)-300,w=(r%3)*30;for(int k=0;k<K;k++)Y[(size_t)r*K+k]=(R()%10==0||r%97==5)?0.0:ldexp(G(R),e+(w?(int)(R()%(2*w))-w:0));}}
 A[(NA-1)/3]=INFINITY;X[NB-1]=NAN;Buf a(NA),b(NB),c(NC+64);CK(cudaMemcpy(a.p,A.data(),NA*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(b.p,X.data(),NB*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(c.p,C.data(),(NC+64)*8,cudaMemcpyHostToDevice));
 Plan q=plan(M,N,K,B,ni,ni,pp);run(a.p,b.p,c.p,q);CK(cudaDeviceSynchronize());CK(cudaMemcpy(C.data(),c.p,(NC+64)*8,cudaMemcpyDeviceToHost));double w=0;long bad=0,nan=0,want=0,over=0;for(int i=0;i<64;i++)over+=C[NC+i]!=12345;
 for(int m=0;m<B;m++)for(int i=0;i<M;i++)for(int j=0;j<N;j++){const double*x=&A[((size_t)m*M+i)*K],*y=&X[((size_t)m*N+j)*K];double ma=0,mb=0,s,g2;bool f=true;for(int k=0;k<K;k++){if(!std::isfinite(x[k])||!std::isfinite(y[k]))f=false;ma=fmax(ma,fabs(x[k]));mb=fmax(mb,fabs(y[k]));}
  double g=C[((size_t)m*M+i)*N+j];if(!f){want++;nan+=std::isnan(g);continue;}if(ma==0||mb==0){bad+=g!=0;continue;}ref(x,y,K,s,g2);double e=fabs((g-s)-g2)/(ma*mb*K);if(!(e<1e-15))bad++;w=fmax(w,e);}
 bool f=bad||over||nan!=want;fails+=f;if(f||B<0)printf("FAIL %dx%dx%d B%d tile %dx%dx%d P%d NT%d: worst %.1e bad %ld nan %ld/%ld over %ld\n",M,N,K,B,q.TR,q.TC,q.SK,q.P,q.NT,w,bad,nan,want,over);}
int main(int ac,char**v){const char*tag=ac>1?v[1]:"ours";
 if(!strcmp(tag,"odd")){int n=0;for(int k:{1,2,3,5,7,8,9,15,16,17,31,33,50,63,64,65,100,127,128,129,200,255,256}){odd(k,k,k,std::max(2,std::min(501,2000000/(k*k*k))));n++;}
  int S[][3]={{1,1,256},{256,1,1},{1,256,1},{3,100,7},{100,3,65},{300,40,17},{40,300,130},{500,500,3},{64,64,256},{68,60,72},{5,5,250},{13,200,64}};for(auto&s:S){odd(s[0],s[1],s[2],7);n++;}
  std::mt19937 R(5);for(int i=0;i<150;i++){int M=1+R()%140,N=1+R()%140,K=1+R()%256;odd(M,N,K,1+R()%6,i%3==0?1+cdiv(std::max(M,N),64)+R()%2:0);n++;}printf("%d shapes tested, %ld failed\n",n,fails);return fails!=0;}
 CB(cublasCreate(&H));
 if(!strcmp(tag,"tune")){for(int n:{24,33,40,48,50,65,80,96,100,129,150,200})for(int i=cdiv(n,64);i<=cdiv(n,64)+3&&n/i>=16;i++)for(int p:{1,2,3,4}){Plan q=plan(n,n,n,1,i,i,p);if(q.smem<=100000&&q.NT<=384&&(p==1||q.NT<=256||n<=96))both("ours",n,i,p);}}
 else for(int n:{8,10,16,20,24,32,33,40,48,50,63,64,65,80,96,100,127,128,129,150,200,250,256})both(tag,n);
 CB(cublasDestroy(H));}
