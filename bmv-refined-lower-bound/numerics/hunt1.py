# Counterexample hunt for L_{n,m}: A_{n,m}(A,B) >= Tr exp(n log A + m log B), in "frustrated" families.
# Family F1: A = diag(spread eigenvalues), B = (1-eps) * simplex Gram matrix (all triangles negative) + eps*I.
# Family F2: random unitary B eigenvectors with extreme spectra (near-singular).
import numpy as np, sys, itertools
exec(open('wordavg.py').read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 11)
def hfun(M,f):
    w,V=np.linalg.eigh(M); return (V*f(w))@V.conj().T
def margin(A,B,n,m):
    lhs=word_avg(A,B,n,m)
    rhs=np.trace(hfun(n*hfun(A,np.log)+m*hfun(B,np.log),np.exp)).real
    return (lhs-rhs)/rhs, lhs, rhs
worst=(1e9,None)
# F1
for d in range(3,9):
    G=(d/(d-1))*(np.eye(d)-np.ones((d,d))/d)       # simplex Gram, rank d-1, off-diagonal -1/(d-1)
    for eps in [0.3,0.1,0.03,0.01,0.003]:
        B=(1-eps)*G+eps*np.eye(d)
        for spread in [0.5,1,2,4,8]:
            for _ in range(4):
                a=np.exp(rng.uniform(-spread,spread,size=d)); A=np.diag(a).astype(complex)
                for (n,m) in [(2,2),(3,3),(4,4),(5,5),(6,6),(3,6),(6,3),(8,8),(10,5),(5,10)]:
                    r,l,R=margin(A,B.astype(complex),n,m)
                    if r<worst[0]: worst=(r,('F1',d,eps,spread,n,m,l,R))
print("F1 worst relative margin:",worst,flush=True)
worst=(1e9,None)
# F2: random structured near-singular
def randU(d):
    X=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); Q,_=np.linalg.qr(X); return Q
for trial in range(4000):
    d=int(rng.integers(3,8))
    U=randU(d); V=randU(d)
    ea=np.exp(rng.uniform(-rng.uniform(0,10),rng.uniform(0,10),size=d)); eb=np.exp(rng.uniform(-rng.uniform(0,10),rng.uniform(0,10),size=d))
    A=(U*ea)@U.conj().T; B=(V*eb)@V.conj().T
    n=int(rng.integers(1,13)); m=int(rng.integers(1,13))
    try:
        r,l,R=margin(A,B,n,m)
    except Exception: continue
    if r<worst[0]: worst=(r,('F2',d,n,m,l,R))
print("F2 worst relative margin:",worst,flush=True)
