# Radial monotonicity: along g(s) = A_{n,m}(exp(X0 + m s Z), exp(Y0 - n s Z)), X0,Y0 diagonal (commuting),
# is g nondecreasing on s >= 0 and nonincreasing on s <= 0?  (Would imply the refined BMV lower bound L.)
import numpy as np, sys
exec(open('wordavg.py').read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 9)
def herm(d,s):
    M=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); return s*(M+M.conj().T)/2
def hexp(H):
    w,V=np.linalg.eigh(H); return (V*np.exp(w))@V.conj().T
ss=np.linspace(-2.5,2.5,41); i0=20
bad=0; tot=0; worst=0; worst_case=None; below=0
for trial in range(int(sys.argv[2]) if len(sys.argv)>2 else 600):
    d=int(rng.integers(2,7)); n=int(rng.integers(1,7)); m=int(rng.integers(1,7))
    X0=np.diag(rng.uniform(-2,2,size=d)).astype(complex); Y0=np.diag(rng.uniform(-2,2,size=d)).astype(complex)
    Z=herm(d,rng.uniform(0.1,1.0)/max(n,m))
    g=np.array([word_avg(hexp(X0+m*s*Z),hexp(Y0-n*s*Z),n,m) for s in ss])
    g0=g[i0]
    up=np.diff(g[i0:])/g0            # should be >= 0
    down=np.diff(g[:i0+1])/g0        # should be <= 0
    viol=min(up.min(), (-down).min())
    tot+=1
    if (g < g0*(1-1e-12)).any(): below+=1     # would be a counterexample to L itself
    if viol < -1e-11:
        bad+=1
        if viol<worst: worst=viol; worst_case=(d,n,m)
print(f"radial monotonicity fails in {bad}/{tot} lines (worst rel step {worst:.3e} at {worst_case}); "
      f"points below the commuting value (L violations): {below}")
