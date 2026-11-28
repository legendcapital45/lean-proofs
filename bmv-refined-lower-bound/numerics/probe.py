# Probe (i) E_{n,m}: A_nm(A,B) >= Tr (A^{n/m} B)^m  and (ii) Dinh's pinching conj: A_nm(A,B) >= Tr(A^n E_A(B)^m)
# using the path expansion A_nm = (1/binom(n+m-1,m-1)) sum_{closed walks i1..im} b_{i1i2}...b_{imi1} h_n(a_{i1},...,a_{im}).
import numpy as np, math, itertools, sys
from scipy.optimize import minimize
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
def hn(xs,n):
    # complete homogeneous symmetric polynomial h_n of the list xs (with repetition), via DP
    c=np.zeros(n+1); c[0]=1.0
    for x in xs:
        for k in range(1,n+1): c[k]+=x*c[k-1]
    return c[n]
def Anm(a,B,n,m):
    d=len(a); tot=0
    for walk in itertools.product(range(d),repeat=m):
        w=1+0j
        for k in range(m): w*=B[walk[k],walk[(k+1)%m]]
        tot+=w*hn([a[i] for i in walk],n)
    return (tot/math.comb(n+m-1,m-1)).real
def Enm_rhs(a,B,n,m):
    Ah=np.diag(np.array(a)**(n/m)); X=Ah@B
    return np.trace(np.linalg.matrix_power(X,m)).real
def pinch_rhs(a,B,n,m):
    return float(sum((a[i]**n)*(B[i,i].real**m) for i in range(len(a))))
def psd_from(x,d):
    L=np.zeros((d,d),dtype=complex); k=0
    for i in range(d):
        for j in range(i+1):
            if i==j: L[i,j]=x[k]; k+=1
            else: L[i,j]=x[k]+1j*x[k+1]; k+=2
    return L@L.conj().T
def nparams(d): return d*d
def obj(x,d,n,m,which):
    a=np.exp(x[:d]); B=psd_from(x[d:],d)
    B=B/np.trace(B).real
    L=Anm(a,B,n,m)
    R=Enm_rhs(a,B,n,m) if which=='E' else pinch_rhs(a,B,n,m)
    scale=max(abs(L),abs(R),1e-300)
    return (L-R)/scale   # want negative
for which in ['E','pinch']:
    for d in [3,4]:
        for (n,m) in [(3,3),(5,3),(8,3),(12,3),(4,4),(6,4),(5,5)]:
            if d==4 and n+m>10: continue
            best=1e9
            for rs in range(6):
                x0=np.concatenate([rng.normal(scale=rng.uniform(0.2,3),size=d), rng.normal(size=nparams(d))])
                try:
                    r=minimize(obj,x0,args=(d,n,m,which),method='Nelder-Mead',options={'maxiter':4000,'fatol':1e-15,'xatol':1e-12})
                except Exception: continue
                best=min(best,r.fun)
            print(f"{which:5s} d={d} (n,m)=({n},{m}): min relative margin (L-R)/max = {best:.3e}",flush=True)
