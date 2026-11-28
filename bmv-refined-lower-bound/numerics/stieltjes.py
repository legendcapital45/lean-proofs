# Is c_n = A_{n,N-n}(A,B), n=0..N, a (truncated) Stieltjes moment sequence?  Test the Hankel conditions:
#   H0 = [c_{i+j}]_{i,j=0..floor(N/2)}  PSD   and   H1 = [c_{i+j+1}]_{i,j=0..floor((N-1)/2)}  PSD.
# For the right-hand side Phi_n = Tr exp(n log A + (N-n) log B) these hold automatically (Stahl's theorem).
import numpy as np, sys
exec(open('wordavg.py').read())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 4)
def randpd(d,spread):
    X=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); Q,_=np.linalg.qr(X)
    return (Q*np.exp(rng.uniform(-spread,spread,size=d)))@Q.conj().T
def hfun(M,f):
    w,V=np.linalg.eigh(M); return (V*f(w))@V.conj().T
def min_rel_eig(seq,shift):
    L=(len(seq)-1-shift)//2
    H=np.array([[seq[i+j+shift] for j in range(L+1)] for i in range(L+1)])
    D=np.diag(1/np.sqrt(np.abs(np.diag(H))))
    return np.linalg.eigvalsh(D@H@D)[0]
worst={'A0':1,'A1':1,'P0':1,'P1':1}
for trial in range(1500):
    d=int(rng.integers(2,5)); N=int(rng.integers(2,11))
    A=randpd(d,rng.uniform(0.2,3)); B=randpd(d,rng.uniform(0.2,3))
    c=[word_avg(A,B,n,N-n) for n in range(N+1)]
    la,lb=hfun(A,np.log),hfun(B,np.log)
    phi=[np.trace(hfun(n*la+(N-n)*lb,np.exp)).real for n in range(N+1)]
    worst['A0']=min(worst['A0'],min_rel_eig(c,0)); worst['A1']=min(worst['A1'],min_rel_eig(c,1))
    worst['P0']=min(worst['P0'],min_rel_eig(phi,0)); worst['P1']=min(worst['P1'],min_rel_eig(phi,1))
print("word averages  c_n : min normalized eigenvalue of H0 = %.3e, of H1 = %.3e"%(worst['A0'],worst['A1']))
print("RHS Phi_n (Stahl)  : min normalized eigenvalue of H0 = %.3e, of H1 = %.3e"%(worst['P0'],worst['P1']))
