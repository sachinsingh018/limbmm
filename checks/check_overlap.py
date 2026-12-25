"""Ports self_overlap/overlap from limbmm.cu and compares them with listing every cell."""
import random,itertools
cells=lambda p,n,s:[p+i*s[0]+j*s[1]+k*s[2] for i in range(n[0]) for j in range(n[1]) for k in range(n[2])]
def selfo(n,s):
    span=0
    for a,m in sorted((abs(x),y) for x,y in zip(s,n)):
        if m>1:
            if a<=span:return True
            span+=(m-1)*a
    return False
def rng(p,n,s):
    e=[(m-1)*x for m,x in zip(n,s)];return p+sum(x for x in e if x<0),p+sum(x for x in e if x>0)
tq=lambda a,b:abs(a)//abs(b)*(1 if (a<0)==(b<0) else -1)
def over(cp,cn,cs,xp,xn,xs):
    a,b=rng(cp,cn,cs);d,e=rng(xp,xn,xs);cs,xs=cs[:],xs[:]
    if b<d or e<a:return 0
    for i in range(3):
        if cn[i]==1:cs[i]=xs[i]
        elif xn[i]==1:xs[i]=cs[i]
        if cs[i]!=xs[i]:return 2
    for i in range(3):
        if cn[i]==xn[i]==1:cs[i]=0
    if selfo([max(a,b) if s else a for a,b,s in zip(cn,xn,cs)],cs):return 2
    o=sorted(range(3),key=lambda i:-abs(cs[i]));off=cp-xp
    for m in range(4):
        r=off;ok=True
        for l in range(3):
            i=o[l];s=cs[i];k=0
            if s:
                k=tq(r,s);rem=r-k*s
                if l<2 and m>>l&1 and rem:k+=-1 if (r<0)!=(s<0) else 1
            r-=k*s
            if not(-cn[i]<k<xn[i]):ok=False;break
        if ok and r==0:return 1
    return 0
random.seed(5);c={};R=random.randint
for _ in range(300000):
    n1,n2=[R(1,3),R(1,4),R(1,4)],None
    n2=[n1[0],R(1,4),R(1,4)]
    w=R(1,9);h=R(1,7);g=R(1,2);s=[w*h*g,w*g,g];q=[0,1,2]
    if R(0,1):s=[s[0],s[2],s[1]]
    if R(0,5)==0:s=[-x if R(0,1) else x for x in s]
    t=s[:] if R(0,3) else [s[0],s[2],s[1]]
    p1,p2=R(0,60),R(0,60);A=cells(p1,n1,s);B=cells(p2,n2,t)
    dup=len(set(A))<len(A);z=selfo(n1,s);assert not(dup and not z),(n1,s)
    if z:continue
    hit=bool(set(A)&set(B));v=over(p1,n1,s,p2,n2,t);assert not(hit and v==0),(p1,n1,s,p2,n2,t);assert not(v==1 and not hit),(p1,n1,s,p2,n2,t)
    c[v,hit]=c.get((v,hit),0)+1
print('no missed overlap; (answer, really overlaps):',c)
