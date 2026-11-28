# Sign-problem-free class: alpha diagonal, beta = D M D* with M real symmetric, nonnegative off-diagonal, D diagonal unitary.
import numpy as np, sys
exec(open('wordavg.py').read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 21)
def hfun(M,f):
    w,V=np.linalg.eigh(M); return (V*f(w))@V.conj().T
worstL=1e9; worstE=1e9
for trial in range(1500):
    d=int(rng.integers(3,10)); n=int(rng.integers(1,11)); m=int(rng.integers(1,11))
    al=np.diag(rng.uniform(-3,3,size=d)).astype(complex)
    Moff=np.abs(rng.normal(size=(d,d)))*rng.uniform(0,2); Moff=(Moff+Moff.T)/2; np.fill_diagonal(Moff,rng.uniform(-3,3,size=d))
    D=np.diag(np.exp(1j*rng.uniform(0,2*np.pi,size=d)))
    be=D@Moff@D.conj().T
    A=hfun(al,np.exp); B=hfun(be,np.exp)
    lhs=word_avg(A,B,n,m)
    L=np.trace(hfun(n*al+m*be,np.exp)).real
    E=np.trace(np.linalg.matrix_power(hfun(al*(n/m),np.exp)@B,m)).real
    worstL=min(worstL,(lhs-L)/L); worstE=min(worstE,(lhs-E)/abs(lhs))
print(f"sign-problem-free class: min relative margin for L = {worstL:+.3e}, for E = {worstE:+.3e}  (1500 trials, d up to 9, n,m up to 10)")
