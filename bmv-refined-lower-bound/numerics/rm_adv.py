# Adversarial search for a violation of radial monotonicity (RM):
#   g(s) = A_{n,m}(exp(X0 + m s Z), exp(Y0 - n s Z)),  X0,Y0 diagonal;  RM: g'(s) >= 0 for s > 0.
# Objective: minimize  s * g'(s) / g(s)  (scale-free), with g' from a centered finite difference.
import numpy as np, sys
from scipy.optimize import minimize
exec(open('wordavg.py').read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 1)
def hexp(H):
    w,V=np.linalg.eigh(H); return (V*np.exp(w))@V.conj().T
def herm_from(x,d):
    H=np.zeros((d,d),dtype=complex); k=0
    for i in range(d):
        H[i,i]=x[k]; k+=1
    for i in range(d):
        for j in range(i+1,d):
            H[i,j]=x[k]+1j*x[k+1]; H[j,i]=np.conj(H[i,j]); k+=2
    return H
def obj(x,d,n,m):
    X0=np.diag(x[:d]).astype(complex); Y0=np.diag(x[d:2*d]).astype(complex); Z=herm_from(x[2*d:2*d+d*d],d)
    s=abs(x[-1])+1e-3
    if np.max(np.abs(x))>8: return 1e3
    g=lambda t: word_avg(hexp(X0+m*t*Z),hexp(Y0-n*t*Z),n,m)
    h=1e-4*s
    gp=(g(s+h)-g(s-h))/(2*h)
    return s*gp/g(s)
pairs=[(1,1),(2,1),(2,2),(3,2),(3,3)]
for d in [2,3,4]:
    for (n,m) in pairs:
        best=1e9
        for rs in range(10):
            x0=np.concatenate([rng.uniform(-3,3,size=2*d), rng.normal(scale=rng.uniform(0.1,1.5),size=d*d), [rng.uniform(0.2,2.0)]])
            r=minimize(obj,x0,args=(d,n,m),method='Nelder-Mead',options={'maxiter':5000,'fatol':1e-15,'xatol':1e-11})
            best=min(best,r.fun)
        print(f"d={d} (n,m)=({n},{m}): min s*g'(s)/g(s) = {best:+.3e}",flush=True)
