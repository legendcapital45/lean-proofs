# Trotter regime test of the refined BMV lower bound L_{N1,N2}:
#   G(k) = A_{kn,km}(e^{a/k}, e^{b/k}) - Tr e^{na+mb}, for growing k.
# A_{p,q}(X,Y) = average of Tr W over words with p X's and q Y's, computed by the exact recursion
#   S_{i,j} = X S_{i-1,j} + Y S_{i,j-1}  (sum of all words), then divided by binom(p+q,p).
import numpy as np, math, sys
from scipy.linalg import expm
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 1)
def word_avg(X,Y,p,q):
    d=X.shape[0]
    prev=[None]*(q+1)
    # row i=0: S_{0,j} = Y^j
    row=[np.eye(d,dtype=complex)]
    for j in range(1,q+1): row.append(Y@row[-1])
    for i in range(1,p+1):
        new=[X@row[0]]
        for j in range(1,q+1): new.append(X@row[j]+Y@new[j-1])
        row=new
    return np.trace(row[q]).real/math.comb(p+q,p)
def herm(d,scale):
    M=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); return scale*(M+M.conj().T)/2
for d in [2,3,4]:
    print(f"=== d={d}")
    for trial in range(6):
        a=herm(d,rng.uniform(0.3,2.0)); b=herm(d,rng.uniform(0.3,2.0))
        for (n,m) in [(1,1),(1,2),(2,3)]:
            T=np.trace(expm(n*a+m*b)).real
            vals=[]
            for k in [1,2,4,8,16,32]:
                Gk=word_avg(expm(a/k),expm(b/k),k*n,k*m)-T
                vals.append(Gk/T)
            print(f" trial{trial} (n,m)=({n},{m}): rel G(k) for k=1,2,4,8,16,32: "+" ".join(f"{v:+.3e}" for v in vals)+f"   k*G(32)/T={32*vals[-1]:+.3e}")
