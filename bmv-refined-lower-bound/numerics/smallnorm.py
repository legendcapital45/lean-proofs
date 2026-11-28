# Check: A_{n,m}(e^{t a}, e^{t b}) - Tr e^{t(n a + m b)} = t^4 * nm(n+m-1)/24 * ||[a,b]||_F^2 + O(t^5)
import numpy as np, sys
import mpmath as mp
mp.mp.dps=50
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 1)
def herm(d):
    M=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); return (M+M.conj().T)/2
def mpexpm(H):   # high-precision exponential of Hermitian matrix via eigendecomposition
    Hm=mp.matrix(H.tolist()); E,Q=mp.eighe(Hm)
    return Q*mp.diag([mp.e**e for e in E])*Q.H
def word_avg_mp(X,Y,p,q):
    d=X.rows; I=mp.eye(d)
    row=[I]
    for j in range(1,q+1): row.append(Y*row[-1])
    for i in range(1,p+1):
        new=[X*row[0]]
        for j in range(1,q+1): new.append(mp.mpf(i)/(i+j)*(X*row[j])+mp.mpf(j)/(i+j)*(Y*new[j-1]))
        row=new
    tr=sum(row[q][k,k] for k in range(d)); return mp.re(tr)
for (d,n,m) in [(2,1,1),(3,2,1),(3,2,3),(4,3,3)]:
    a=herm(d); b=herm(d); C=a@b-b@a; cnorm=np.linalg.norm(C)**2
    pred=n*m*(n+m-1)/24*cnorm
    out=[]
    for t in [mp.mpf('0.02'),mp.mpf('0.01'),mp.mpf('0.005')]:
        ta=(np.array(a)*float(t)); tb=(np.array(b)*float(t))
        Ea=mpexpm(a*complex(t)); Eb=mpexpm(b*complex(t)); EH=mpexpm((n*a+m*b)*complex(t))
        D=word_avg_mp(Ea,Eb,n,m)-mp.re(sum(EH[k,k] for k in range(d)))
        out.append(float(D/t**4))
    print(f"d={d} (n,m)=({n},{m}): D/t^4 at t=.02,.01,.005: {out[0]:.8f} {out[1]:.8f} {out[2]:.8f}   predicted {pred:.8f}")
