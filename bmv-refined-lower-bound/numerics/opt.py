import numpy as np, math, sys
from scipy.optimize import minimize
sys.path.insert(0,'bmv'); 
exec(open('bmv/scan.py').read().split("worst_upper=")[0])  # reuse helper defs
def herm(x,d):
    H=np.zeros((d,d),dtype=complex); k=0
    for i in range(d):
        H[i,i]=x[k]; k+=1
    for i in range(d):
        for j in range(i+1,d):
            H[i,j]=x[k]+1j*x[k+1]; H[j,i]=np.conj(H[i,j]); k+=2
    return H
def params(d): return d*d
def objective(x,d,n,m,which):
    k=params(d); A=hexp(herm(x[:k],d)); B=hexp(herm(x[k:],d))
    T,P,L=chain(A,B,n,m)
    if which=='upper': return -(P-T)/abs(T)   # maximize P-T
    else: return -(L-P)/abs(L)                 # maximize L-P
best={}
rng2=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
for which in ['upper','lower']:
    for d in [2,3]:
        for (n,m) in [(2,2),(2,3),(3,3),(2,4),(3,4),(4,4),(2,6),(3,5),(5,5)]:
            bestval=-1e9; bestx=None
            for rs in range(5):
                x0=rng2.normal(scale=rng2.uniform(0.3,2.5),size=2*params(d))
                try:
                    r=minimize(objective,x0,args=(d,n,m,which),method='Nelder-Mead',options={'maxiter':3000,'xatol':1e-10,'fatol':1e-14})
                    r=minimize(objective,r.x,args=(d,n,m,which),method='BFGS',options={'maxiter':400})
                except Exception as e:
                    continue
                val=-r.fun
                if val>bestval: bestval, bestx = val, r.x
            best[(which,d,n,m)]=(bestval,bestx)
            print(f"{which:5s} d={d} n={n} m={m}: max relative violation = {bestval:.3e}", flush=True)
np.save('bmv/best.npy', np.array([(k,v[0]) for k,v in best.items()],dtype=object), allow_pickle=True)
