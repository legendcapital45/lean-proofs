# Brute-force check of Hägele's Prop. 2 (m=3, d=3) against the literal word average, for several n.
import numpy as np, itertools, math
rng=np.random.default_rng(11)
def hn(xs,n):
    c=np.zeros(n+1); c[0]=1
    for x in xs:
        for k in range(1,n+1): c[k]+=x*c[k-1]
    return c[n]
def Delta(x,y,z,n): return hn([x,y,z],n)/math.comb(n+2,2)-(x*y*z)**(n/3)
def word_average(A,B,n,m):
    tot=0; cnt=0
    for pos in itertools.combinations(range(n+m),m):
        M=np.eye(3,dtype=complex)
        for t in range(n+m): M=M@(B if t in pos else A)
        tot+=np.trace(M); cnt+=1
    return (tot/cnt).real
worst=0
for trial in range(30):
    n=int(rng.integers(1,9))
    a=np.exp(rng.normal(size=3)); A=np.diag(a).astype(complex)
    X=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)); B=X@X.conj().T
    lhs=word_average(A,B,n,3)-np.trace(np.linalg.matrix_power(np.diag(a**(n/3))@B,3)).real
    T=B[0,1]*B[1,2]*B[2,0]
    rhs=sum(3*B[p,p].real*abs(B[p,q])**2*Delta(a[p],a[p],a[q],n) for p in range(3) for q in range(3) if p!=q)+6*T.real*Delta(a[0],a[1],a[2],n)
    worst=max(worst,abs(lhs-rhs)/max(1,abs(lhs)))
    assert lhs>=-1e-9*max(1,abs(lhs)), ("E violated?", n, lhs)
print("max relative mismatch between brute-force word average and Prop. 2 identity:", worst)
print("E_{n,3} >= 0 held in all", 30, "random trials (n=1..8)")
