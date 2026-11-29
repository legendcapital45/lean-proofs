"""Structure of the forced kernels' correlations rho(s,t) = K(s,t)/sqrt(K(s,s)K(t,t)).
Markov test: for s < t < u compare rho(s,u) with rho(s,t)*rho(t,u)."""
from mpmath import mp, mpf, sqrt
mp.dps = 40
def D(x, y, z): return (x**3 + y**3 + z**3 + x*x*y + x*x*z + y*y*x + y*y*z + z*z*x + z*z*y - 9*x*y*z) / 10
def sig(c, a): return (c - a) * sqrt((c + 4*a) / 10)       # signed sqrt of D(c,a,a) about centre c
def P_N1(a, b, c):   # variant N1: min-centre forced (a < b <= c)
    return D(a, b, c) - sig(c, a) * sig(c, b)
def N_P1(c, a, b):   # variant P1: max-centre forced (a <= b < c)
    return D(a, b, c) - sig(a, b) * sig(a, c)
def rho(K, s, t): return K(s, t) / sqrt(K(s, s) * K(t, t))
KA = lambda s, t: P_N1(mpf(1), min(s, t), max(s, t))
KB = lambda s, t: N_P1(mpf(1), min(s, t), max(s, t))
print("variant N1 (centre a=1, points above):")
for (s, t, u) in [(1.5, 2, 3), (1.1, 1.2, 1.3), (2, 5, 20), (1.01, 3, 100)]:
    s, t, u = mpf(s), mpf(t), mpf(u)
    print(f"  s,t,u={float(s)},{float(t)},{float(u)}: rho(s,u)={float(rho(KA,s,u)):.10f}  rho(s,t)rho(t,u)={float(rho(KA,s,t)*rho(KA,t,u)):.10f}")
print("variant P1 (centre c=1, points below):")
for (s, t, u) in [(0.1, 0.3, 0.6), (0.5, 0.6, 0.7), (0.01, 0.2, 0.9), (0.001, 0.002, 0.5)]:
    s, t, u = mpf(s), mpf(t), mpf(u)
    print(f"  s,t,u={float(s)},{float(t)},{float(u)}: rho(s,u)={float(rho(KB,s,u)):.12f}  rho(s,t)rho(t,u)={float(rho(KB,s,t)*rho(KB,t,u)):.12f}")
