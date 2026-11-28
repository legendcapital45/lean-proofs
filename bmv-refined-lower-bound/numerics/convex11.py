# n=m=1: is f(P) = Tr(e^P e^{H0-P}) convex in P (fixed H0)?  Test second differences on random lines (not
# necessarily through commuting points).  Also test the (n,m) cases separately to see where convexity breaks.
import numpy as np, sys
exec(open('wordavg.py').read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 5)
def herm(d,s):
    M=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); return s*(M+M.conj().T)/2
def hexp(H):
    w,V=np.linalg.eigh(H); return (V*np.exp(w))@V.conj().T
for (n,m) in [(1,1),(2,1),(2,2),(3,3),(5,5)]:
    bad=0; tot=0; worst=0
    for trial in range(1200 if (n,m)==(1,1) else 400):
        d=int(rng.integers(2,6))
        al=herm(d,rng.uniform(0.2,3)); be=herm(d,rng.uniform(0.2,3)); dl=herm(d,1.0); dl/=np.linalg.norm(dl)
        h=0.05*rng.uniform(0.2,3)
        F=lambda t: word_avg(hexp(al+m*t*dl),hexp(be-n*t*dl),n,m)
        f0,fp,fm=F(0),F(h),F(-h)
        sd=(fp-2*f0+fm)/(h*h)/f0
        tot+=1
        if sd< -1e-9: bad+=1; worst=min(worst,sd)
    print(f"(n,m)=({n},{m}): slice-convexity violated on {bad}/{tot} random lines (worst normalized 2nd diff {worst:.3e})",flush=True)
