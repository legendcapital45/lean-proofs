# Adversarial tests of two candidate lemmas that would each imply the general lower bound.
import numpy as np, math, sys
from scipy.optimize import minimize
exec(open('wordavg.py').read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 2)
def hfun(A,f):
    w,V=np.linalg.eigh(A); return (V*f(w))@V.conj().T
def herm_from(x,d):
    H=np.zeros((d,d),dtype=complex); k=0
    for i in range(d):
        H[i,i]=x[k]; k+=1
    for i in range(d):
        for j in range(i+1,d):
            H[i,j]=x[k]+1j*x[k+1]; H[j,i]=np.conj(H[i,j]); k+=2
    return H
def lemma_a(x,d,n,m):      # monotonicity under refinement: A_nm(A,B) - A_{2n,2m}(A^1/2,B^1/2) >= 0 ?
    a=herm_from(x[:d*d],d); b=herm_from(x[d*d:],d)
    A=hfun(a,np.exp); B=hfun(b,np.exp); Ah=hfun(a/2,np.exp); Bh=hfun(b/2,np.exp)
    lhs=word_avg(A,B,n,m); rhs=word_avg(Ah,Bh,2*n,2*m)
    return (lhs-rhs)/abs(lhs)
def lemma_b(x,d,n,m):      # Gibbs-basis pinching: A_nm(A,B) - sum_i <v_i,A v_i>^n <v_i,B v_i>^m >= 0 ?
    a=herm_from(x[:d*d],d); b=herm_from(x[d*d:],d)
    A=hfun(a,np.exp); B=hfun(b,np.exp)
    w,V=np.linalg.eigh(n*a+m*b)
    pin=sum((V[:,i].conj()@A@V[:,i]).real**n*(V[:,i].conj()@B@V[:,i]).real**m for i in range(d))
    lhs=word_avg(A,B,n,m)
    return (lhs-pin)/abs(lhs)
for name,fn in [("(a) refinement monotonicity",lemma_a),("(b) Gibbs-basis pinching",lemma_b)]:
    for d in [2,3,4]:
        for (n,m) in [(1,1),(2,2),(3,2),(3,3),(4,4)]:
            best=1e9
            for rs in range(8):
                x0=rng.normal(scale=rng.uniform(0.3,2.0),size=2*d*d)
                try:
                    r=minimize(fn,x0,args=(d,n,m),method='Nelder-Mead',options={'maxiter':4000,'fatol':1e-14,'xatol':1e-10})
                    best=min(best,r.fun)
                except Exception: pass
            print(f"{name}  d={d} (n,m)=({n},{m}): min relative margin = {best:+.3e}",flush=True)
