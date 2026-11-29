"""Spectrum of T = rho1^{-1/2} F2 rho1^{-1/2} on L^2(0,inf) (Nystrom with log-spaced nodes).
K PSD for all point sets  <=  rho1 I + F2 >= 0  <=>  lambda_min(T) >= -1.   Schur test needs ||T|| <= 1."""
import numpy as np
def rho1(x, w): return (17*x**3 + 33*x**2*w + 21*x*w**2 + 3*w**3) / (5 * (x + w)**1.5 * (5*x + w)**1.5)
def F2(m, M, w):
    num = 42*M**2*m**2 + 15*M**2*m*w + M**2*w**2 + 18*M*m**3 + 78*M*m**2*w + 26*M*m*w**2 + 2*M*w**3 + 24*m**3*w + 34*m**2*w**2 + 11*m*w**3 + w**4
    return 4 * num / (5 * (M + w)**1.5 * (M + 4*m + w)**3.5)
for w in (0.0, 1.0):
    for N, lo, hi in [(400, 1e-6, 1e6), (800, 1e-8, 1e8)]:
        t = np.linspace(np.log(lo), np.log(hi), N); x = np.exp(t); dx = x * (t[1] - t[0])   # quadrature weights
        mn = np.minimum.outer(x, x); mx = np.maximum.outer(x, x)
        Fm = F2(mn, mx, w)
        r = rho1(x, w)
        T = Fm * np.sqrt(np.outer(dx, dx)) / np.sqrt(np.outer(r, r))
        ev = np.linalg.eigvalsh(T)
        print(f"w={w} N={N} [{lo:g},{hi:g}]: lambda_min(T) = {ev[0]:+.4f}, lambda_max(T) = {ev[-1]:+.4f}", flush=True)
