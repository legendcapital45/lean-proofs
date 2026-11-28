# Bonus closed form: R(n+1,k) = k * sum_{t=k}^{n} {n brace t}_k * A005121(t), with r-Stirling numbers (Broder 1984).
from functools import lru_cache
@lru_cache(None)
def rS(n,m,r):          # r-Stirling numbers of the 2nd kind, standard recurrence
    if n < r or m < r or m > n: return 0
    if n == r: return 1 if m == r else 0
    return m*rS(n-1,m,r) + rS(n-1,m-1,r)
N=40
R={(1,1):1}
for n in range(2,N+1):
    for k in range(1,n): R[(n,k)]=k*sum(R[(n-1,j)] for j in range(k,n))
    R[(n,n)]=sum(R[(n,j)] for j in range(1,n))
ok=all(R[(n+1,k)]==k*sum(rS(n,t,k)*R[(t,t)] for t in range(k,n+1)) for n in range(1,N) for k in range(1,n+1))
print("R(n+1,k) = k*sum_t S_k(n,t) a(t) for all 1<=k<=n<%d:"%N, ok)
