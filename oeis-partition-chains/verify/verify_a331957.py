# Kurkov conjecture (A331957): a(n) = R(n,0), R(0,0)=1, R(n,k)=(k+1)*Sum_{j=k..n-1}R(n-1,j) (0<=k<n), R(n,n)=Sum_{j<n}R(n,j)
b = {}
for line in open('data/b331957.txt'):
    s=line.split()
    if len(s)==2 and not line.startswith('#'): b[int(s[0])]=int(s[1])
N = max(b)
R = {(0,0):1}
for n in range(1,N+1):
    for k in range(0,n):
        R[(n,k)] = (k+1)*sum(R[(n-1,j)] for j in range(k,n))
    R[(n,n)] = sum(R[(n,j)] for j in range(0,n))
S={(0,0):1}
for n in range(1,N+1):
    S[(n,0)]=0
    for k in range(1,n+1): S[(n,k)]=k*S.get((n-1,k),0)+S.get((n-1,k-1),0)
c={0:1}
for n in range(1,N+1): c[n]=1+sum(S[(n,k)]*c[k] for k in range(1,n))
print("b-file range", min(b), max(b))
print("R(n,0)==b-file for all n:", all(R[(n,0)]==b[n] for n in b))
print("R(n,0)==1+sum S(n,k)c(k) for n<=%d:"%N, all(R[(n,0)]==c[n] for n in range(N+1)))
print([R[(n,0)] for n in range(10)])
