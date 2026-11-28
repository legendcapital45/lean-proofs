# (n,m)=(4,4), d=3: verify the m=4 path identity and test relaxations.
import numpy as np, itertools, math
from scipy.optimize import minimize
rng=np.random.default_rng(5)
n=4; m=4; NC=math.comb(n+m-1,m-1)  # 35
def h(xs,n):
    c=np.zeros(n+1); c[0]=1
    for x in xs:
        for k in range(1,n+1): c[k]+=x*c[k-1]
    return c[n]
def Dl(xs): return h(xs,n)/NC - np.prod(xs)**(n/m)
def exact_diff(a,B):
    tot=0
    for w in itertools.product(range(3),repeat=4):
        wt=B[w[0],w[1]]*B[w[1],w[2]]*B[w[2],w[3]]*B[w[3],w[0]]
        tot+=wt*Dl([a[i] for i in w])
    return tot.real
def identity(a,B):
    b=lambda i,j:B[i,j]; T=B[0,1]*B[1,2]*B[2,0]
    s=0
    for i in range(3):
        for j in range(3):
            if i!=j: s+=4*b(i,i).real**2*abs(b(i,j))**2*Dl([a[i],a[i],a[i],a[j]])
    for i,j in [(0,1),(0,2),(1,2)]:
        s+=(4*b(i,i).real*b(j,j).real*abs(b(i,j))**2+2*abs(b(i,j))**4)*Dl([a[i],a[i],a[j],a[j]])
    for i in range(3):
        j,k=[x for x in range(3) if x!=i]
        s+=(8*b(i,i).real*T.real+4*abs(b(i,j))**2*abs(b(i,k))**2)*Dl([a[i],a[i],a[j],a[k]])
    return s
# check identity on random PSD B
for _ in range(5):
    X=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)); B=X@X.conj().T; a=np.exp(rng.normal(size=3))
    print("identity check:", exact_diff(a,B), identity(a,B))
# relaxed F: Re T replaced by its lower bound -U*prod(beta) (ignoring the det constraint)
def F_relaxed(beta,u,a):
    U=u[0]*u[1]*u[2]; P=np.prod(beta)
    uu={(0,1):u[0],(0,2):u[1],(1,2):u[2]}
    g=lambda i,j: uu[(min(i,j),max(i,j))]
    s=0
    for i in range(3):
        for j in range(3):
            if i!=j: s+=4*beta[i]**3*beta[j]*g(i,j)**2*Dl([a[i],a[i],a[i],a[j]])
    for i,j in [(0,1),(0,2),(1,2)]:
        s+=beta[i]**2*beta[j]**2*(4*g(i,j)**2+2*g(i,j)**4)*Dl([a[i],a[i],a[j],a[j]])
    for i in range(3):
        j,k=[x for x in range(3) if x!=i]
        s+=(-8*beta[i]*P*U+4*beta[i]**2*beta[j]*beta[k]*g(i,j)**2*g(i,k)**2)*Dl([a[i],a[i],a[j],a[k]])
    return s
def obj(x, use_det):
    beta=np.exp(x[0:3]); u=1/(1+np.exp(-x[3:6])); a=np.exp(x[6:9])
    if use_det:
        U=np.prod(u); S=np.sum(u**2)
        if 1-S+2*U < 0: return 1e3   # infeasible magnitudes (no PSD B with these |entries|)
    val=F_relaxed(beta,u,a)
    scale=np.prod(beta)*np.prod(u)*max(abs(Dl([a[0],a[0],a[1],a[2]])),1e-300)
    return val/ (np.sum(beta)**4*np.max(a)**4)
best=1e9
for rs in range(40):
    x0=rng.normal(scale=1.5,size=9)
    r=minimize(obj,x0,args=(False,),method='Nelder-Mead',options={'maxiter':20000,'fatol':1e-16,'xatol':1e-12})
    best=min(best,r.fun)
print("min normalized F_relaxed (no det constraint):",best)
best=1e9; arg=None
for rs in range(40):
    x0=rng.normal(scale=1.5,size=9)
    r=minimize(obj,x0,args=(True,),method='Nelder-Mead',options={'maxiter':20000,'fatol':1e-16,'xatol':1e-12})
    if r.fun<best: best,arg=r.fun,r.x
print("min normalized F_relaxed (with feasibility 1-sum u^2+2U>=0):",best)
