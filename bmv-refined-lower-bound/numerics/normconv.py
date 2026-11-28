# Is phi(s) = log || e^{(X0+sZ)/2} e^{(Y0-sZ)/2} ||_op convex in s (X0,Y0 commuting)?  Random + adversarial.
import numpy as np, sys
from scipy.optimize import minimize
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 8)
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
def phi(X0,Y0,Z,s):
    return np.log(np.linalg.norm(hexp((X0+s*Z)/2)@hexp((Y0-s*Z)/2),2))
def obj(x,d):
    X0=np.diag(x[:d]).astype(complex); Y0=np.diag(x[d:2*d]).astype(complex); Z=herm_from(x[2*d:2*d+d*d],d)
    s=abs(x[-1])+1e-3
    if np.max(np.abs(x))>8: return 1e3
    h=1e-3*max(s,0.1)
    return (phi(X0,Y0,Z,s+h)-2*phi(X0,Y0,Z,s)+phi(X0,Y0,Z,s-h))/(h*h)
# random
bad=0; tot=0
for trial in range(2000):
    d=int(rng.integers(2,6)); x=np.concatenate([rng.uniform(-2,2,2*d),rng.normal(scale=rng.uniform(0.2,1.5),size=d*d),[rng.uniform(0.05,3)]])
    v=obj(x,d); tot+=1
    if v< -1e-6: bad+=1
print(f"random: log-norm convexity violated at {bad}/{tot} points")
for d in [2,3,4]:
    best=1e9
    for rs in range(10):
        x0=np.concatenate([rng.uniform(-2,2,2*d),rng.normal(scale=rng.uniform(0.2,1.5),size=d*d),[rng.uniform(0.05,3)]])
        r=minimize(obj,x0,args=(d,),method='Nelder-Mead',options={'maxiter':5000,'fatol':1e-12,'xatol':1e-10})
        best=min(best,r.fun)
    print(f"adversarial d={d}: min second derivative of log-norm = {best:+.4e}",flush=True)
