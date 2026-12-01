"""General n (m = 3), analytic continuation across the diagonal:
   sigma_c(a) sigma_c(b) = (c-a)(c-b) sqrt(q(c,a) q(c,b)),  q(c,x) = D_n(c,x,x)/(c-x)^2  (analytic, > 0).
   Kt(m,M) = D_n(a,a+m,a+M) - M (M-m) sqrt(q(a+M,a) q(a+M,a+m)).
Jumps: rho0 = (d_m - d_M)Kt|_{m=M},  F1 = d_m d_M Kt,  rho1 = (d_m - d_M)F1|_{m=M},  F2 = d_m d_M F1."""
import sys, numpy as np
from mpmath import mp, mpf, sqrt, binomial, diff
mp.dps = 60
n = int(sys.argv[1]); a = mpf(sys.argv[2])
def h(n, x, y, z):
    s = mpf(0)
    for i in range(n + 1):
        for j in range(n + 1 - i): s += x**i * y**j * z**(n - i - j)
    return s
def D(x, y, z): return h(n, x, y, z) / binomial(n + 2, 2) - (x * y * z) ** (mpf(n) / 3)
from mpmath import taylor
_qcache = {}
def q(c, x):
    # q(c,x) = D(c,x,x)/(c-x)^2, analytic; near x = c use the Taylor expansion of D(c,.,.) about c (D, D' vanish there)
    if abs(c - x) > mpf(10)**-6: return D(c, x, x) / (c - x)**2
    key = mp.nstr(c, 40)
    if key not in _qcache: _qcache[key] = taylor(lambda t: D(c, t, t), c, 14)
    co = _qcache[key]; d = x - c
    return sum(co[k] * d**(k - 2) for k in range(2, len(co)))
def Kt(m, M): return D(a, a + m, a + M) - M * (M - m) * sqrt(q(a + M, a) * q(a + M, a + m))
def rho0(x): return diff(lambda p, r: Kt(p, r), (x, x), (1, 0)) - diff(lambda p, r: Kt(p, r), (x, x), (0, 1))
def F1(m, M): return diff(lambda p, r: Kt(p, r), (m, M), (1, 1))
def rho1(x): return diff(lambda p, r: Kt(p, r), (x, x), (2, 1)) - diff(lambda p, r: Kt(p, r), (x, x), (1, 2))
print(f"n={n}, a={a}: F1(1e-6,M) for M = 0.5, 2: {[mp.nstr(F1(mpf('1e-6'), mpf(M)), 6) for M in ('0.5', '2')]}", flush=True)
print(f"   rho0(x), x = 0.1, 1, 10: {[mp.nstr(rho0(mpf(x)), 6) for x in ('0.1', '1', '10')]}", flush=True)
print(f"   rho1(x), x = 0.01, 0.1, 1, 10: {[mp.nstr(rho1(mpf(x)), 6) for x in ('0.01', '0.1', '1', '10')]}", flush=True)
if n == 3:
    w = 5 * a; x = mpf(1)
    print(f"   exact n=3: rho0(1) = {mp.nstr(x*sqrt((x+w)*(5*x+w))/5, 8)}, rho1(1) = {mp.nstr((17*x**3+33*x**2*w+21*x*w**2+3*w**3)/(5*((x+w)*(5*x+w))**1.5), 8)}")
