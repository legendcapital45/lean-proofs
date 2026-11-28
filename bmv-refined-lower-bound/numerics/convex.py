# Is F_H(gamma) = A_{n,m}(exp(alpha+m*gamma), exp(beta-n*gamma)) convex in gamma (fixed H = n alpha + m beta)?
# Test second differences along random lines; also check (a) whether commuting configs are global minima on the slice.
import numpy as np, sys
exec(open('wordavg.py').read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 3)
def herm(d,s):
    M=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); return s*(M+M.conj().T)/2
def hexp(H):
    w,V=np.linalg.eigh(H); return (V*np.exp(w))@V.conj().T
def F(al,be,g,n,m): return word_avg(hexp(al+m*g),hexp(be-n*g),n,m)
worst=1e9; neg=0; tot=0
for trial in range(1500):
    d=int(rng.integers(2,5)); n=int(rng.integers(1,5)); m=int(rng.integers(1,5))
    al=herm(d,rng.uniform(0.2,2)); be=herm(d,rng.uniform(0.2,2))
    g0=herm(d,rng.uniform(0,1.5)); dl=herm(d,1.0); dl/=np.linalg.norm(dl)
    h=0.05
    f0=F(al,be,g0,n,m); fp=F(al,be,g0+h*dl,n,m); fm=F(al,be,g0-h*dl,n,m)
    sd=(fp-2*f0+fm)/(h*h)/abs(f0)
    tot+=1
    if sd< -1e-6: neg+=1
    worst=min(worst,sd)
print(f"normalized second differences: min = {worst:+.4e};  negative in {neg}/{tot} random lines")
