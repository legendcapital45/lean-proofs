"""Rational variant of the explicit certificate (n = 3).  Max-centre kernel: rank one + nugget,
   tau_c(a) = (c-a) sqrt(c/10) mu(a/c),  mu(t) <= sqrt(1+4t)  (rational),  N_c(a,b) = tau_c(a) tau_c(b) (a != b),
   N_c(a,a) = Delta(c,a,a) >= tau_c(a)^2.   Then P_a(b,c) = Delta(a,b,c) - tau_c(a) tau_c(b) (b < c) is RATIONAL,
   with diagonal P_a(b,b) = Delta(a,b,b).  Test PSD of P on random point sets / grids for several mu."""
import numpy as np
def D(x, y, z): return (x**3 + y**3 + z**3 + x*x*y + x*x*z + y*y*x + y*y*z + z*z*x + z*z*y - 9*x*y*z) / 10
mus = {"sqrt (exact rank one)": lambda t: np.sqrt(1 + 4*t),
       "Pade11 (1+3t)/(1+t)": lambda t: (1 + 3*t) / (1 + t),
       "Pade22": lambda t: (1 + 5*t + 5*t*t) / (1 + 3*t + t*t)}
def tau(mu, c, a): return (c - a) * np.sqrt(c / 10) * mu(a / c)
def Pker(mu, a, b, c):
    lo, hi = min(b, c), max(b, c)
    if lo == hi: return D(a, lo, lo)
    return D(a, lo, hi) - tau(mu, hi, a) * tau(mu, hi, lo)
rng = np.random.default_rng(2)
for name, mu in mus.items():
    t = np.linspace(0, 1, 1001); assert np.all(mu(t)**2 <= 1 + 4*t + 1e-12), name
    worst = np.inf
    for a0 in (1.0, 0.0):
        for trial in range(3000):
            N = rng.integers(2, 9); pts = (a0 + np.exp(rng.uniform(-7, 5, N))) if a0 > 0 else np.exp(rng.uniform(-6, 6, N))
            M = np.array([[Pker(mu, a0, p, q) for q in pts] for p in pts]); dg = np.sqrt(np.diag(M))
            worst = min(worst, np.linalg.eigvalsh(M / np.outer(dg, dg))[0])
        pts = (a0 + np.geomspace(1e-3, 1e3, 200)) if a0 > 0 else np.geomspace(1e-3, 1e3, 200)
        M = np.array([[Pker(mu, a0, p, q) for q in pts] for p in pts]); dg = np.sqrt(np.diag(M))
        worst = min(worst, np.linalg.eigvalsh(M / np.outer(dg, dg))[0])
    print(f"{name:24s}: min normalised eigenvalue over random sets and 200-pt grids (a=1, a=0): {worst:+.3e}", flush=True)
