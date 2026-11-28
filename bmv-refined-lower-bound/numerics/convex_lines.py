# Conjecture C: for commuting (diagonal) X0, Y0 and ANY Hermitian Z,
#   g(s) = A_{n,m}( exp(X0 + m s Z), exp(Y0 - n s Z) )   is convex in s on all of R.
# (g'(0)=0 at the commuting point, so C would imply the refined BMV lower bound L.)
import numpy as np, sys
exec(open('wordavg.py').read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 9)
def herm(d,s):
    M=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); return s*(M+M.conj().T)/2
def hexp(H):
    w,V=np.linalg.eigh(H); return (V*np.exp(w))@V.conj().T
ss=np.linspace(-2.5,2.5,41)
bad=0; tot=0; worst=1e9; worst_case=None
for trial in range(int(sys.argv[2]) if len(sys.argv)>2 else 600):
    d=int(rng.integers(2,7)); n=int(rng.integers(1,7)); m=int(rng.integers(1,7))
    X0=np.diag(rng.uniform(-2,2,size=d)).astype(complex); Y0=np.diag(rng.uniform(-2,2,size=d)).astype(complex)
    Z=herm(d,rng.uniform(0.1,1.0)/max(n,m))
    g=np.array([word_avg(hexp(X0+m*s*Z),hexp(Y0-n*s*Z),n,m) for s in ss])
    d2=(g[2:]-2*g[1:-1]+g[:-2])/g.min()
    tot+=1
    if d2.min()< -1e-10:
        bad+=1
        if d2.min()<worst: worst=d2.min(); worst_case=(d,n,m)
print(f"lines through commuting points: non-convex in {bad}/{tot}; worst normalized 2nd difference {worst if bad else 'n/a'} at {worst_case}")
