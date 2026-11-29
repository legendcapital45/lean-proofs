"""High-precision check of the forced kernel P_0 (and P_1) for n = 6, 9 (double precision fails by cancellation)."""
import sys
from mpmath import mp, mpf, sqrt, binomial, matrix, eigsy
mp.dps = 50
def h(n, a, b, c):
    s = mpf(0)
    for i in range(n + 1):
        for j in range(n + 1 - i): s += a**i * b**j * c**(n - i - j)
    return s
def D(n, a, b, c): return h(n, a, b, c) / binomial(n + 2, 2) - (a * b * c) ** (mpf(n) / 3)
def sig(n, c, a): return sqrt(max(D(n, c, a, a), mpf(0)))
def P(n, a, b, c):
    lo, hi = min(b, c), max(b, c); return D(n, a, lo, hi) - sig(n, hi, a) * sig(n, hi, lo)
for n in (6, 9):
    for a0, lo, hi in [(mpf(0), mpf("1e-2"), mpf("1e2")), (mpf(1), mpf("1.001"), mpf(100))]:
        N = 40; pts = [lo * (hi / lo) ** (mpf(k) / (N - 1)) for k in range(N)]
        K = matrix(N, N)
        for i in range(N):
            for j in range(N): K[i, j] = P(n, a0, pts[i], pts[j])
        dg = [sqrt(K[i, i]) for i in range(N)]
        for i in range(N):
            for j in range(N): K[i, j] /= dg[i] * dg[j]
        ev = eigsy(K, eigvals_only=True)
        print(f"n={n}, a={float(a0)}: {N} log-spaced points in [{float(lo)}, {float(hi)}]: min eigenvalue {mp.nstr(min(ev), 6)}", flush=True)
