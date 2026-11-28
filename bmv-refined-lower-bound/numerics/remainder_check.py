# Check that G(k) - c1/k = O(1/k^2): k^2 (G(k) - c1/k) should converge to a constant c2.
import numpy as np, math, sys
import mpmath as mp
from scipy.linalg import expm
exec(open("trotter_c1_amlm.py").read().split("worst=0")[0]); exec(open("wordavg.py").read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 5)
for d in [2,3,4]:
    for trial in range(2):
        a=herm(d,rng.uniform(0.2,1.0)); b=herm(d,rng.uniform(0.2,1.0))
        for (n,m) in [(1,1),(2,3)]:
            T=np.trace(expm(n*a+m*b)).real; c1=c1_amlm(a,b,n,m)
            row=[]
            for k in [16,32,64,128,256]:
                G=word_avg(expm(a/k),expm(b/k),k*n,k*m)-T
                row.append(k*k*(G-c1/k))
            print(f"d={d} t{trial} (n,m)=({n},{m}): c1={c1:.5e}  k^2(G-c1/k) at k=16..256: "+"  ".join(f"{v:.5e}" for v in row))
