# Normalized adversarial search: minimize (A_nm - Phi) / (Phi * min(1, ||[alpha,beta]||_F^2)) over Hermitian alpha, beta.
import numpy as np, sys
from scipy.optimize import minimize
exec(open('wordavg.py').read())
seed=int(sys.argv[1]) if len(sys.argv)>1 else 1
rng=np.random.default_rng(seed)
def herm_from(x,d):
    H=np.zeros((d,d),dtype=complex); k=0
    for i in range(d):
        H[i,i]=x[k]; k+=1
    for i in range(d):
        for j in range(i+1,d):
            H[i,j]=x[k]+1j*x[k+1]; H[j,i]=np.conj(H[i,j]); k+=2
    return H
def hexp(H):
    w,V=np.linalg.eigh(H); return (V*np.exp(w))@V.conj().T
def obj(x,d,n,m):
    al=herm_from(x[:d*d],d); be=herm_from(x[d*d:],d)
    if np.max(np.abs(x))>12: return 1e3
    A=hexp(al); B=hexp(be)
    lhs=word_avg(A,B,n,m); rhs=np.trace(hexp(n*al+m*be)).real
    c=np.linalg.norm(al@be-be@al)**2
    return (lhs-rhs)/(rhs*min(1.0,c)+1e-300)
dims=[int(s) for s in sys.argv[2].split(',')] if len(sys.argv)>2 else [3,4,5]
for d in dims:
    for (n,m) in [(2,2),(3,3),(4,4),(3,5),(2,6),(5,5)]:
        best=1e9; bestx=None
        for rs in range(10):
            x0=rng.normal(scale=rng.uniform(0.3,2.5),size=2*d*d)
            r=minimize(obj,x0,args=(d,n,m),method='Nelder-Mead',options={'maxiter':6000,'fatol':1e-14,'xatol':1e-10})
            if r.fun<best: best,bestx=r.fun,r.x
        print(f"d={d} (n,m)=({n},{m}): min normalized margin = {best:+.4e}",flush=True)
