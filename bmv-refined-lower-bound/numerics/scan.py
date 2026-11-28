# Numerical scan of the refined BMV chain (Open Quantum Problem #40, Hägele):
#   tr(A^n B^m) >= p_nm(A,B) >= tr exp(n log A + m log B),
#   p_nm = coefficient of t^n s^m in tr (tA+sB)^(n+m), divided by binom(n+m, n).
import numpy as np, itertools, math, sys
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
def word_sum(A,B,n,m):
    d=A.shape[0]; S={}
    S[(0,0)]=np.eye(d,dtype=complex)
    for a in range(n+1):
        for b in range(m+1):
            if a==0 and b==0: continue
            X=np.zeros((d,d),dtype=complex)
            if a>0: X+=A@S[(a-1,b)]
            if b>0: X+=B@S[(a,b-1)]
            S[(a,b)]=X
    return S[(n,m)]
def hlog(A):
    w,V=np.linalg.eigh(A); return (V*np.log(w))@V.conj().T
def hexp(H):
    w,V=np.linalg.eigh(H); return (V*np.exp(w))@V.conj().T
def mpow(A,k):
    w,V=np.linalg.eigh(A); return (V*w**k)@V.conj().T
def chain(A,B,n,m):
    T=np.trace(mpow(A,n)@mpow(B,m)).real
    P=np.trace(word_sum(A,B,n,m)).real/math.comb(n+m,n)
    L=np.trace(hexp(n*hlog(A)+m*hlog(B))).real
    return T,P,L
def randpd(d,cplx=True,spread=3.0):
    X=rng.normal(size=(d,d))+(1j*rng.normal(size=(d,d)) if cplx else 0)
    Q,_=np.linalg.qr(X)
    ev=np.exp(rng.uniform(-spread,spread,size=d))
    return (Q*ev)@Q.conj().T
worst_upper=(1e9,None); worst_lower=(1e9,None)
for trial in range(20000):
    d=rng.choice([2,3,4]); n=int(rng.integers(1,7)); m=int(rng.integers(1,7))
    A=randpd(d,cplx=bool(rng.integers(0,2)),spread=float(rng.uniform(0.2,4))); B=randpd(d,cplx=bool(rng.integers(0,2)),spread=float(rng.uniform(0.2,4)))
    T,P,L=chain(A,B,n,m)
    ru=(T-P)/abs(T); rl=(P-L)/abs(P) if P!=0 else -1
    if ru<worst_upper[0]: worst_upper=(ru,(d,n,m,T,P,L))
    if rl<worst_lower[0]: worst_lower=(rl,(d,n,m,T,P,L))
print("min relative (T-P)/T  :",worst_upper)
print("min relative (P-L)/P  :",worst_lower)
