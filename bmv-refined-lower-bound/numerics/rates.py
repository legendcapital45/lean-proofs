# Large-deviation rates: L_{n,m} for n,m -> infinity with n/(n+m) = p fixed requires R_A(p) >= R_Phi(p), where
#   R_A(p)   = lim (1/N) log A_{pN,qN}(A,B) = min_t [ log lambda_max(e^t A + B) - p t ] - H(p)
#   R_Phi(p) = lim (1/N) log Tr exp(pN log A + qN log B) = lambda_max(p log A + q log B).
import numpy as np, sys
from scipy.optimize import minimize_scalar
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
def H(p): return -p*np.log(p)-(1-p)*np.log(1-p)
def lmax(M): return np.linalg.eigvalsh(M)[-1]
def hlog(A):
    w,V=np.linalg.eigh(A); return (V*np.log(w))@V.conj().T
def RA(A,B,p):
    f=lambda t: np.log(lmax(np.exp(t)*A+B))-p*t
    r=minimize_scalar(f,bounds=(-60,60),method='bounded',options={'xatol':1e-12})
    return r.fun-H(p)
def RPhi(A,B,p):
    return lmax(p*hlog(A)+(1-p)*hlog(B))
def randpd(d,spread):
    X=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); Q,_=np.linalg.qr(X)
    return (Q*np.exp(rng.uniform(-spread,spread,size=d)))@Q.conj().T
worst={}
for d in [2,3,4,6]:
    w=(1e9,None)
    for trial in range(3000):
        sp=rng.uniform(0.1,6); A=randpd(d,sp); B=randpd(d,rng.uniform(0.1,6)); p=rng.uniform(0.05,0.95)
        gap=RA(A,B,p)-RPhi(A,B,p)
        if gap<w[0]: w=(gap,(sp,p))
    worst[d]=w
    print(f"d={d}: min over 3000 random trials of R_A - R_Phi = {w[0]:+.3e}",flush=True)
