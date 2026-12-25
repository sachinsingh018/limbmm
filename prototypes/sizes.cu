// sizes.cu : batched FP64-quality matrix multiply for many sizes, integer math only, raced against cuBLAS.
// C[i][j] = sum_k A[i][k]*B[j][k]. A is MxK, B is NxK (rows of B^T), C is MxN, all row-major and packed back to back.
// Work is cut into TxT output tiles. Each GPU block does P tiles; each thread owns 4x4 outputs.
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

template<int T,int P> constexpr int smem_bytes(){return 2*P*T*((T+1)*8+4);}
template<int M,int N,int K,int T,int P> __global__ void gemm(const double*A,const double*B,double*C,int tiles){
 constexpr int NT=P*T*T/16,R=P*T,TJ=N/T,TM=(M/T)*TJ;
 static_assert(M%T==0&&N%T==0&&K%T==0&&K<=256&&(K==T||K%32==0),"unsupported shape");
 extern __shared__ int2 sml[]; int2 (*sA)[T+1]=(int2(*)[T+1])sml,(*sB)[T+1]=sA+R; int*eA=(int*)(sA+2*R),*eB=eA+R;
 const int t=threadIdx.x,first=blockIdx.x*P;
 // an incomplete last block repeats the final tile (writes the same values)
 auto rowA=[&](int r){int q=min(first+r/T,tiles-1);return (const uint64_t*)A+((size_t)(q/TM)*M+(q%TM)/TJ*T+r%T)*K;};
 auto rowB=[&](int r){int q=min(first+r/T,tiles-1);return (const uint64_t*)B+((size_t)(q/TM)*N+(q%TM)%TJ*T+r%T)*K;};
 // each thread belongs to one tile: it loads, multiplies and writes only that tile
 constexpr int TT=T*T/16; const int p=t/TT,u=t%TT,q0=min(first+p,tiles-1),ti=(u/(T/4))*4,tj=(u%(T/4))*4,si=p*T+ti,sj=p*T+tj;
 const uint64_t*pa=rowA(p*T),*pb=rowB(p*T);
 const int r0=u/T,cc=u%T; pa+=r0*K+cc;pb+=r0*K+cc; int2*wa=&sA[p*T+r0][cc],*wb=&sB[p*T+r0][cc];const int*xa=eA+p*T+r0,*xb=eB+p*T+r0; constexpr int H=T/16;
 uint64_t ra[16],rb[16];
 if constexpr(K==T){
#pragma unroll
  for(int g=0;g<16;g++){ra[g]=pa[g*H*K];rb[g]=pb[g*H*K];*(uint64_t*)&wa[g*H*(T+1)]=ra[g];*(uint64_t*)&wb[g*H*(T+1)]=rb[g];}
  if(t<2*R)eA[t]=0; if(NT<2*R){for(int i=t+NT;i<2*R;i+=NT)eA[i]=0;}
  __syncthreads();
  int r=t/(T/16),h=(t%(T/16))*16,ma=0,mb=0;
#pragma unroll
  for(int c=0;c<16;c++){ma=max(ma,sA[r][h+c].y&0x7fffffff);mb=max(mb,sB[r][h+c].y&0x7fffffff);}
  atomicMax(&eA[r],ma>>20);atomicMax(&eB[r],mb>>20);
 }else{int lane=t&31;
  for(int r=t>>5;r<2*R;r+=NT/32){const int*x=(const int*)(r<R?rowA(r):rowB(r-R));int m=0;
#pragma unroll
   for(int c=lane;c<K;c+=32)m=max(m,x[2*c+1]&0x7fffffff);
#pragma unroll
   for(int s=16;s;s>>=1)m=max(m,__shfl_xor_sync(0xffffffffu,m,s));
   if(lane==0)eA[r]=m>>20;}}
 __syncthreads();
 int64_t c0[16],c1[16],c2[16]; for(int i=0;i<16;i++)c0[i]=c1[i]=c2[i]=0;
#pragma unroll 1
 for(int s=0;s<K;s+=T){
#pragma unroll
  for(int g=0;g<16;g++){if(K>T){ra[g]=pa[g*H*K+s];rb[g]=pb[g*H*K+s];}
   wa[g*H*(T+1)]=cv(ra[g],xa[g*H]);wb[g*H*(T+1)]=cv(rb[g],xb[g*H]);}
  __syncthreads();
#pragma unroll 8
  for(int k=0;k<T;k++){ int2 a[4],b[4];
#pragma unroll
   for(int i=0;i<4;i++){a[i]=sA[si+i][k];b[i]=sB[sj+i][k];}
#pragma unroll
   for(int i=0;i<4;i++)
#pragma unroll
    for(int j=0;j<4;j++){int q=i*4+j;c0[q]=mws(a[i].x,b[j].x,c0[q]);c1[q]=mws(a[i].x,b[j].y,c1[q]);c1[q]=mws(a[i].y,b[j].x,c1[q]);c2[q]=mws(a[i].y,b[j].y,c2[q]);}}
  __syncthreads();}
 double*c=C+(size_t)(q0/TM)*M*N+((q0%TM)/TJ*T+ti)*N+(q0%TM)%TJ*T+tj;
#pragma unroll
 for(int q=0;q<16;q++){__int128 v=(__int128)c0[q]+((__int128)c1[q]<<27)+((__int128)c2[q]<<54);c[(q>>2)*N+(q&3)]=fin128(v,eA[si+(q>>2)],eB[sj+(q&3)]);}}

#define CK(x) do{cudaError_t e_=(x);if(e_!=cudaSuccess){printf("CUDA error line %d: %s\n",__LINE__,cudaGetErrorString(e_));exit(1);}}while(0)
#define CB(x) do{cublasStatus_t e_=(x);if(e_!=CUBLAS_STATUS_SUCCESS){printf("cuBLAS error line %d: %d\n",__LINE__,(int)e_);exit(1);}}while(0)
template<class F> double ms(F f,int reps){cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));f();f();CK(cudaDeviceSynchronize());std::vector<float>v;
 for(int i=0;i<reps;i++){CK(cudaEventRecord(a));f();CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));float t;CK(cudaEventElapsedTime(&t,a,b));v.push_back(t);}std::sort(v.begin(),v.end());return v[reps/2];} // median
template<int M,int N,int K,int T,int P> void run(const double*a,const double*b,double*c,int B){
 constexpr int sm=smem_bytes<T,P>();int tiles=B*(M/T)*(N/T);CK(cudaFuncSetAttribute(gemm<M,N,K,T,P>,cudaFuncAttributeMaxDynamicSharedMemorySize,sm));
 gemm<M,N,K,T,P><<<(tiles+P-1)/P,P*T*T/16,sm>>>(a,b,c,tiles);CK(cudaGetLastError());}
// exact-ish reference (double-double) for one output
static void ref(const double*x,const double*y,int K,double&s,double&c){s=c=0;for(int k=0;k<K;k++){double p=x[k]*y[k],q=std::fma(x[k],y[k],-p),z=s+p,bb=z-s;c+=((s-(z-bb))+(p-bb))+q;s=z;}}
struct Buf{double*p;Buf(size_t n){CK(cudaMalloc(&p,n*8));}~Buf(){cudaFree(p);}};
static cublasHandle_t H; static const char*tag; static int reps=15,minK=0;
template<int M,int N,int K,int T,int P> void race(int B,const char*where){
 if(K<minK)return; bool ours=!strcmp(tag,"ours");
 size_t NA=(size_t)B*M*K,NB=(size_t)B*N*K,NC=(size_t)B*M*N;std::vector<double>A(NA),X(NB),C(NC);std::mt19937_64 R(3);std::normal_distribution<double>G;
 size_t ua=std::min<size_t>(NA,(size_t)16*M*K),ub=std::min<size_t>(NB,(size_t)16*N*K);
 for(size_t i=0;i<NA;i++)A[i]=i<ua?G(R):A[i-ua]; for(size_t i=0;i<NB;i++)X[i]=i<ub?G(R):X[i-ub];
 Buf a(NA),b(NB),c(NC);CK(cudaMemcpy(a.p,A.data(),NA*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(b.p,X.data(),NB*8,cudaMemcpyHostToDevice));CK(cudaMemset(c.p,0,NC*8));
 double one=1,zero=0,t=ours?ms([&]{run<M,N,K,T,P>(a.p,b.p,c.p,B);},reps)
  :ms([&]{CB(cublasDgemmStridedBatched(H,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&one,b.p,K,(long long)N*K,a.p,K,(long long)M*K,&zero,c.p,N,(long long)M*N,B));},reps);
 CK(cudaGetLastError());CK(cudaMemcpy(C.data(),c.p,NC*8,cudaMemcpyDeviceToHost));double e2=0,d2=0;
 for(int m:{0,B-1})for(int i=0;i<M;i++)for(int j=0;j<N;j++){double s,q;ref(&A[((size_t)m*M+i)*K],&X[((size_t)m*N+j)*K],K,s,q);double e=(C[((size_t)m*M+i)*N+j]-s)-q;e2+=e*e;d2+=(s+q)*(s+q);}
 printf("%s|%dx%dx%d|T%d P%d|%s|%d|%.4f|%.4f|%.1e\n",tag,M,N,K,ours?T:0,ours?P:0,where,B,t,2.0*B*M*N*K/(t*1e9),sqrt(e2/d2));fflush(stdout);}
// small batch: about 17 MB in total, fits the 48 MB L2. big batch: about 400 MB, lives in DRAM.
template<int n,int T,int P> void both(){int big=4096*64*64/(n*n);race<n,n,n,T,P>(std::max(big/24,1),"cache");race<n,n,n,T,P>(big,"dram");}
// odd inputs: huge spread of row sizes, wide spread inside rows, zeros, one Inf row and one NaN row, batch not a multiple of P
template<int M,int N,int K,int T,int P> void odd(int B){size_t NA=(size_t)B*M*K,NB=(size_t)B*N*K,NC=(size_t)B*M*N;std::vector<double>A(NA),X(NB),C(NC+64);std::mt19937_64 R(9);std::normal_distribution<double>G;
 for(int s=0;s<2;s++){auto&Y=s?X:A;int rows=B*(s?N:M);for(int r=0;r<rows;r++){int e=(int)(R()%600)-300,w=(r%3)*30;for(int k=0;k<K;k++)Y[(size_t)r*K+k]=(R()%10==0||r%97==5)?0.0:ldexp(G(R),e+(w?(int)(R()%(2*w))-w:0));}}
 A[(size_t)3*K+7]=INFINITY;X[(size_t)N*K*(B-1)+1]=NAN;Buf a(NA),b(NB),c(NC+64);CK(cudaMemcpy(a.p,A.data(),NA*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(b.p,X.data(),NB*8,cudaMemcpyHostToDevice));
 for(auto&v:C)v=12345;CK(cudaMemcpy(c.p,C.data(),(NC+64)*8,cudaMemcpyHostToDevice));run<M,N,K,T,P>(a.p,b.p,c.p,B);CK(cudaDeviceSynchronize());CK(cudaMemcpy(C.data(),c.p,(NC+64)*8,cudaMemcpyDeviceToHost));
 double w=0;long bad=0,nan=0,want=0,over=0;for(int i=0;i<64;i++)over+=C[NC+i]!=12345;
 for(int m=0;m<B;m++)for(int i=0;i<M;i++)for(int j=0;j<N;j++){const double*x=&A[((size_t)m*M+i)*K],*y=&X[((size_t)m*N+j)*K];double ma=0,mb=0,s,q;bool f=true;for(int k=0;k<K;k++){if(!std::isfinite(x[k])||!std::isfinite(y[k]))f=false;ma=fmax(ma,fabs(x[k]));mb=fmax(mb,fabs(y[k]));}
  double g=C[((size_t)m*M+i)*N+j];if(!f){want++;nan+=std::isnan(g);continue;}if(ma==0||mb==0){bad+=g!=0;continue;}ref(x,y,K,s,q);double e=fabs((g-s)-q)/(ma*mb*K);if(!(e<1e-15))bad++;w=fmax(w,e);}
 printf("odd %3dx%3dx%3d T%d P%-2d B=%4d: worst %.1e of scale, bad %ld, NaN flagged %ld/%ld, wrote past end %ld %s\n",M,N,K,T,P,B,w,bad,nan,want,over,(bad||over||nan!=want)?"FAIL":"ok");fflush(stdout);}
int main(int ac,char**v){tag=ac>1?v[1]:"ours";if(ac>2)minK=atoi(v[2]);if(ac>3)reps=atoi(v[3]);
 if(!strcmp(tag,"odd")){odd<16,16,16,16,4>(1001);odd<16,16,16,16,8>(1001);odd<16,16,16,16,16>(1001);odd<32,32,32,32,1>(301);odd<32,32,32,32,2>(301);odd<32,32,32,32,4>(301);
  odd<48,48,48,48,2>(101);odd<64,64,64,64,1>(59);odd<96,96,96,32,1>(21);odd<128,128,128,64,1>(11);odd<192,192,192,64,1>(5);odd<256,256,256,64,1>(3);odd<128,64,256,64,1>(7);odd<64,192,128,64,1>(7);return 0;}
 bool ours=!strcmp(tag,"ours");CB(cublasCreate(&H));int ver;CB(cublasGetVersion(H,&ver));printf("# cuBLAS %d mode %s\n",ver,tag);
 both<16,16,4>();if(ours){both<16,16,8>();both<16,16,16>();}
 both<32,32,1>();if(ours){both<32,32,2>();both<32,32,4>();}
 both<48,48,2>();both<64,64,1>();both<96,32,1>();both<128,64,1>();both<192,64,1>();both<256,64,1>();
 CB(cublasDestroy(H));}
