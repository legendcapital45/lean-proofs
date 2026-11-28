# Adversarial test: is (P,Q) -> Tr(e^P e^Q) jointly convex?  And is the slice function convex (V,-V)?
import numpy as np, sys
from scipy.optimize import minimize
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 2)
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
def sec(x,d,slice_only):
    k=d*d
    P=herm_from(x[:k],d); Q=herm_from(x[k:2*k],d); V=herm_from(x[2*k:3*k],d)
    W=-V if slice_only else herm_from(x[3*k:4*k],d)
    nv=np.sqrt(np.linalg.norm(V)**2+np.linalg.norm(W)**2); V=V/nv; W=W/nv
    if np.max(np.abs(x[:2*k]))>6: return 1e3
    f=lambda t: np.trace(hexp(P+t*V)@hexp(Q+t*W)).real
    h=1e-3
    return (f(h)-2*f(0)+f(-h))/(h*h)/f(0)
for slice_only in [True,False]:
    for d in [2,3,4]:
        best=1e9
        for rs in range(12):
            nvar=(3 if slice_only else 4)*d*d
            x0=rng.normal(scale=rng.uniform(0.3,2.0),size=nvar)
            r=minimize(sec,x0,args=(d,slice_only),method='Nelder-Mead',options={'maxiter':6000,'fatol':1e-13,'xatol':1e-10})
            best=min(best,r.fun)
        print(f"{'slice (V,-V)' if slice_only else 'joint (V,W)'}  d={d}: min normalized 2nd derivative = {best:+.4e}",flush=True)
