"""Simulates the bookkeeping of package/limbmm/limbmm.cu: loads, exponent scans and writes, for both walking orders."""
import random
cd=lambda a,b:(a+b-1)//b; up=lambda a,m:cd(a,m)*m
def plan(M,N,K,force=0):
    T=0
    if not force:
        for t in (64,32,48):
            if M%t==N%t==K%t==0: T=t;break
        else: T=16 if M==N==K==16 else 0
    if T: TR=TC=SK=T;P={16:4,48:2}.get(T,1)
    else:
        TR=up(cd(M,cd(M,64)),4);TC=up(cd(N,cd(N,64)),4);SK=up(cd(K,cd(K,64)),8);at=TR*TC//16;row=(SK+1)*8+4;best,be=1,0
        for p in range(1,33):
            nt=up(p*at,32)
            if p>1 and(nt>256 or p*(TR+TC)*row>100000):break
            e=p*at/nt*(.97 if nt<64 else 1)
            if e>be+.03:be,best=e,p
        if at==144 and 2*(TR+TC)*row<=100000:best=2
        elif at>=64:best=1
        P=best
    return T,TR,TC,SK,P,up(P*(TR*TC//16),32),P*(TR+TC)*((SK+1)*8+4)
def check(M,N,K,B,kfa,kfb,force):
    T,TR,TC,SK,P,NT,sm=plan(M,N,K,force);NI=cd(M,TR);NJ=cd(N,TC);TM=NI*NJ;tiles=B*TM;assert sm<=101376 and NT<=1024 and NT%32==0
    AT=TR//4*(TC//4);W4=TC//4;wrote={}
    for blk in range(cd(tiles,P)):
        for p in range(P):
            if blk*P+p>=tiles: continue
            z=blk*P+p;m=z//TM;ri=z%TM//NJ*TR;cj=z%TM%NJ*TC;hr=T or min(TR,M-ri);hc=T or min(TC,N-cj)
            for nr,h,kf in((TR,hr,kfa),(TC,hc,kfb)):
                L,H=(SK,nr) if kf else (nr,SK);seen={}
                for u in range(AT):
                    a,b=divmod(u,L);da,db=divmod(AT,L)
                    while a<H:
                        k=(a,b) if kf else (b,a);assert k not in seen;seen[k]=1;a+=da;b+=db
                        if b>=L:b-=L;a+=1
                assert len(seen)==nr*SK and all(r<nr and c<SK for r,c in seen)
                if K>SK and not kf:
                    G=max(1,AT//nr);sc={}
                    for u in range(AT):
                        for j in range(u%nr if u<G*nr else nr,h,AT):
                            for c in range(u//nr,K,G): assert (j,c) not in sc;sc[j,c]=1
                    assert len(sc)==h*K
            for u in range(AT):
                for g in range(16):
                    i=u//W4*4+g//4;j=u%W4*4+g%4
                    if i<hr and j<hc: k=(m,ri+i,cj+j);assert k not in wrote and k[1]<M and k[2]<N;wrote[k]=1
        if K>SK and (kfa or kfb): assert {r for w in range(NT//32) for r in range(w,P*(TR+TC),NT//32)}==set(range(P*(TR+TC)))
    assert len(wrote)==B*M*N
random.seed(1);n=0
for f in (0,1):
    for s in [(1,1,1),(16,16,16),(32,64,96),(48,96,144),(64,64,128),(96,96,96),(127,1,255),(1,127,80),(5,200,256),(128,64,64)]:
        for x in range(4): check(*s,3,x&1,x>>1,f);n+=1
for _ in range(150): check(*(random.randint(1,140) for _ in range(2)),random.randint(1,256),random.randint(1,3),random.random()<.5,random.random()<.5,0);n+=1
print(n,'cases ok')
