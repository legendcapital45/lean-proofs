# Robust re-test: log-eigenvalues of R(s) = F F*, F = e^{P/2} e^{Q/2}, via singular values (log lambda = 2 log sigma).
import numpy as np, sys
import mpmath as mp
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 4)
def herm(d,s):
    M=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); return s*(M+M.conj().T)/2
def hexp(H):
    w,V=np.linalg.eigh(H); return (V*np.exp(w))@V.conj().T
ss=np.linspace(0,3,61)
bad=0; badnorm=0; tot=0; nanlines=0; worst=0; worstcase=None
for trial in range(int(sys.argv[2]) if len(sys.argv)>2 else 3000):
    d=int(rng.integers(2,7))
    X0=np.diag(rng.uniform(-2,2,size=d)).astype(complex); Y0=np.diag(rng.uniform(-2,2,size=d)).astype(complex)
    Z=herm(d,rng.uniform(0.1,1.5))
    partial=[]; ok=True
    for s in ss:
        P=X0+s*Z; Q=Y0-s*Z
        F=hexp(P/2)@hexp(Q/2)
        sv=np.linalg.svd(F,compute_uv=False)
        if (sv<=0).any() or not np.isfinite(sv).all(): ok=False; break
        partial.append(np.cumsum(2*np.log(np.sort(sv)[::-1])))
    if not ok: nanlines+=1; continue
    partial=np.array(partial); inc=np.diff(partial,axis=0)
    tot+=1
    scale=max(1.0,np.abs(partial).max())
    v=inc[:,:-1].min()/scale
    if v< -1e-10: 
        bad+=1
        if v<worst: worst=v; worstcase=(d,)
    if inc[:,0].min()/scale< -1e-10: badnorm+=1
print(f"lines tested {tot} (skipped as numerically degenerate: {nanlines}); log-majorization monotonicity violated: {bad} "
      f"(worst rel step {worst:.3e}); top-eigenvalue monotonicity violated: {badnorm}")
