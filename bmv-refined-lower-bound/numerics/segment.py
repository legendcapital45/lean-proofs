# Along the segment from (alpha,beta) to its dephased version (E_H alpha, E_H beta), H = n alpha + m beta:
#   f(t) = A_{n,m}( exp(alpha - t*alpha_off), exp(beta - t*beta_off) ),  t in [0,1],
# where X_off is the off-diagonal part of X in H's eigenbasis.  n alpha_off + m beta_off = 0, so H is fixed.
# f(1) = Tr e^H. L <=> f(0) >= f(1).  Test: monotone decreasing? convex?
import numpy as np, sys
exec(open('wordavg.py').read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 7)
def herm(d,s):
    M=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); return s*(M+M.conj().T)/2
def hexp(H):
    w,V=np.linalg.eigh(H); return (V*np.exp(w))@V.conj().T
stats={'nonmono':0,'nonconvex':0,'tot':0}; worst_conv=1e9; worst_mono=1e9
ts=np.linspace(0,1,21)
for trial in range(800):
    d=int(rng.integers(2,6)); n=int(rng.integers(1,6)); m=int(rng.integers(1,6))
    al=herm(d,rng.uniform(0.2,2.5)); be=herm(d,rng.uniform(0.2,2.5))
    H=n*al+m*be; w,V=np.linalg.eigh(H)
    def off(X):
        Y=V.conj().T@X@V; Y=Y-np.diag(np.diag(Y)); return V@Y@V.conj().T
    ao,bo=off(al),off(be)
    f=np.array([word_avg(hexp(al-t*ao),hexp(be-t*bo),n,m) for t in ts])
    T=np.trace(hexp(H)).real
    assert abs(f[-1]-T)<1e-8*T
    df=np.diff(f)/f[0]; d2=(f[2:]-2*f[1:-1]+f[:-2])/f[0]
    stats['tot']+=1
    if df.max()>1e-12: stats['nonmono']+=1
    if d2.min()< -1e-12: stats['nonconvex']+=1
    worst_mono=min(worst_mono,-df.max()); worst_conv=min(worst_conv,d2.min())
print(stats, " most-increasing step (rel):",-worst_mono, " most-negative 2nd diff (rel):",worst_conv)
