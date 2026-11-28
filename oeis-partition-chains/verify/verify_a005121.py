# Verify the Mohapatra conjecture for A005121 against (1) OEIS b-file, (2) Lengyel recurrence,
# and (3) the intermediate identity R(n,k) = sum_t R(t,t) W(t,n,k) used in the proof.
N = 100
# OEIS b-file
bfile = {}
for line in open('data/b005121.txt'):
    line=line.strip()
    if line and not line.startswith('#'):
        n,v=line.split(); bfile[int(n)]=int(v)
# Conjectured triangle
R = {(1,1):1}
for n in range(2,N+1):
    for k in range(1,n):
        R[(n,k)] = k*sum(R[(n-1,j)] for j in range(k,n))
    R[(n,n)] = sum(R[(n,j)] for j in range(1,n))
# Stirling2
S = {(0,0):1}
for n in range(1,N+1):
    S[(n,0)] = 0
    for k in range(1,n+1):
        S[(n,k)] = k*S.get((n-1,k),0) + S.get((n-1,k-1),0)
# Lengyel recurrence
a = {1:1}
for n in range(2,N+1):
    a[n] = sum(S[(n,k)]*a[k] for k in range(1,n))
ok_b = all(R[(n,n)]==bfile[n] for n in range(1,N+1))
ok_L = all(R[(n,n)]==a[n] for n in range(1,N+1))
print("b-file has n =",min(bfile),"..",max(bfile))
print("R(n,n) == OEIS b-file for n=1..%d:"%N, ok_b)
print("R(n,n) == Lengyel recurrence for n=1..%d:"%N, ok_L)
# h_m(1..t) == S(m+t,t)
H = {}
def h(m,t):
    if m==0: return 1
    if t==0: return 0
    if (m,t) in H: return H[(m,t)]
    H[(m,t)] = t*h(m-1,t) + h(m,t-1); return H[(m,t)]
print("h_m(1..t)==S(m+t,t) for m+t<=100:", all(h(m,t)==S[(m+t,t)] for t in range(0,101) for m in range(0,101-t)))
# Brute-force W(t,n,k) by explicit weakly-decreasing sequences for small n, check R(n,k) decomposition
from itertools import combinations_with_replacement
from math import prod
def W(t,n,k):
    L=n-t
    tot=0
    # weakly decreasing sequences t>=i_{t+1}>=...>=i_n=k  <=> multisets of size L-1 from [k..t] plus last=k
    for ms in combinations_with_replacement(range(k,t+1), L-1):
        tot += prod(ms)*k
    return tot
ok_W = all(R[(n,k)] == sum(R[(t,t)]*W(t,n,k) for t in range(k,n)) for n in range(2,12) for k in range(1,n))
print("R(n,k) == sum_t R(t,t) W(t,n,k) (brute force) for n<=11:", ok_W)
print([R[(n,n)] for n in range(1,11)])
