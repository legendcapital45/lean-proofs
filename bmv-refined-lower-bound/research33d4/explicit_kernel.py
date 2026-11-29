"""Explicit one-sided kernels for E_{3,3} in all dimensions (n = 3, Delta(x,y,y) = (x-y)^2 (x+4y)/10).
Variant N1: max-centre kernel rank one  N_c(a,b) = (c-a)(c-b) sqrt((c+4a)(c+4b))/10   (PSD automatically);
            min-centre kernel forced    P_a(b,c) = Delta(a,b,c) - N_c(a,b)   (a < b <= c),  must be PSD on (a,inf).
Variant P1: min-centre kernel rank one  P_a(b,c) = (b-a)(c-a) sqrt((a+4b)(a+4c))/10;
            max-centre kernel forced    N_c(a,b) = Delta(a,b,c) - P_a(b,c)   (a <= b < c),  must be PSD on (0,c)."""
import numpy as np
def D(x, y, z): return (x**3 + y**3 + z**3 + x*x*y + x*x*z + y*y*x + y*y*z + z*z*x + z*z*y - 9*x*y*z) / 10
def N1(c, a, b): return (c - a) * (c - b) * np.sqrt((c + 4*a) * (c + 4*b)) / 10
def P1(a, b, c): return (b - a) * (c - a) * np.sqrt((a + 4*b) * (a + 4*c)) / 10
def P_forced(a, b, c):   # centre a = min; b, c > a
    lo, hi = min(b, c), max(b, c); return D(a, lo, hi) - N1(hi, a, lo)
def N_forced(c, a, b):   # centre c = max; a, b < c
    lo, hi = min(a, b), max(a, b); return D(lo, hi, c) - P1(lo, hi, c)
rng = np.random.default_rng(4)
for name, K, sampler in [("variant N1: forced min-centre kernel P_1 on (1,inf)", lambda u, v: P_forced(1.0, u, v), lambda N: 1 + np.exp(rng.uniform(-6, 4, N))),
                         ("variant N1, centre a=0: P_0 on (0,inf)", lambda u, v: P_forced(0.0, u, v), lambda N: np.exp(rng.uniform(-4, 4, N))),
                         ("variant P1: forced max-centre kernel N_1 on (0,1)", lambda u, v: N_forced(1.0, u, v), lambda N: rng.uniform(0, 1, N) ** rng.uniform(0.3, 4))]:
    worst = np.inf; wpts = None
    for t in range(4000):
        N = rng.integers(2, 9); pts = sampler(N)
        M = np.array([[K(p, q) for q in pts] for p in pts]); dg = np.sqrt(np.clip(np.diag(M), 1e-300, None))
        ev = np.linalg.eigvalsh(M / np.outer(dg, dg))[0]
        if ev < worst: worst, wpts = ev, pts
    print(f"{name}: min eigenvalue of normalised kernel matrices = {worst:+.4e}  at {np.round(np.sort(wpts), 4)}", flush=True)
