import numpy as np, math, sys
from scipy.linalg import expm
exec(open('c1check_base.py').read().split("for d in [2,3,4]:")[0])
def c1_amlm(a,b,n,m):
    X=n*a+m*b; w,V=np.linalg.eigh(X)
    Y=V.conj().T@(a-b)@V
    tot=0.0
    for i in range(len(w)):
        for j in range(len(w)):
            if i==j: continue
            u,v=np.exp(w[i]),np.exp(w[j])
            AM=(u+v)/2; LM=(u-v)/(w[i]-w[j]) if abs(w[i]-w[j])>1e-14 else u
            tot+=abs(Y[i,j])**2*(AM-LM)
    return n*m/(2*(n+m))*tot
worst=0
for d in [2,3,4,5]:
    for trial in range(4):
        a=herm(d,rng.uniform(0.2,1.2)); b=herm(d,rng.uniform(0.2,1.2))
        for (n,m) in [(1,1),(2,1),(2,3),(3,5)]:
            T=np.trace(expm(n*a+m*b)).real
            ks=[32,64,128]
            G=[word_avg(expm(a/k),expm(b/k),k*n,k*m)-T for k in ks]
            r1=2*(ks[1]*G[1])-ks[0]*G[0]; r2=2*(ks[2]*G[2])-ks[1]*G[1]
            rich=(4*r2-r1)/3 if False else r2
            f=c1_amlm(a,b,n,m)
            worst=max(worst,abs(r2/f-1))
            print(f"d={d} t{trial} (n,m)=({n},{m}): extrapolated c1 = {r2:.8e};  AM-LM formula = {f:.8e};  ratio = {r2/f:.6f}")
print("max |ratio-1| =",worst)
