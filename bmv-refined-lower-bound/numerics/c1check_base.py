# Compare the conjectured first-order Trotter coefficient c1 with Richardson-extrapolated k*G(k).
import numpy as np, math, sys
from scipy.linalg import expm
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 3)
def word_avg(X,Y,p,q):
    d=X.shape[0]
    row=[np.eye(d,dtype=complex)]
    for j in range(1,q+1): row.append(Y@row[-1])
    for i in range(1,p+1):
        new=[X@row[0]]
        for j in range(1,q+1): new.append(X@row[j]+Y@new[j-1])
        row=new
    return np.trace(row[q]).real/math.comb(p+q,p)
def herm(d,s):
    M=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); return s*(M+M.conj().T)/2
def c1_formula(a,b,n,m):
    X=n*a+m*b; w,V=np.linalg.eigh(X)
    K=V.conj().T@(a@b-b@a)@V
    tot=0.0
    for i in range(len(w)):
        for j in range(len(w)):
            L=np.exp(w[i]) if abs(w[i]-w[j])<1e-12 else (np.exp(w[i])-np.exp(w[j]))/(w[i]-w[j])
            tot+=abs(K[i,j])**2*L
    return n*m*(n+m)/24*tot
for d in [2,3,4]:
    for trial in range(3):
        a=herm(d,rng.uniform(0.2,1.0)); b=herm(d,rng.uniform(0.2,1.0))
        for (n,m) in [(1,1),(2,1),(2,3)]:
            T=np.trace(expm(n*a+m*b)).real
            ks=[16,32,64]
            G=[word_avg(expm(a/k),expm(b/k),k*n,k*m)-T for k in ks]
            # Richardson: kG(k) = c1 + c2/k + ...  ->  c1 ~ 2*(2k)G(2k) - kG(k)
            r1=2*(ks[1]*G[1])-ks[0]*G[0]; r2=2*(ks[2]*G[2])-ks[1]*G[1]
            print(f"d={d} t{trial} (n,m)=({n},{m}): extrapolated c1 = {r2:.6e} (prev {r1:.6e});  formula c1 = {c1_formula(a,b,n,m):.6e};  ratio = {r2/c1_formula(a,b,n,m):.5f}")
