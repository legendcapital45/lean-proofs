"""(1) Check K(x,y) = int_0^min rho0 + int_0^x int_0^y F1   and   F1(x,y) = int_0^min rho1 + int_0^x int_0^y F2 numerically.
(2) Stress-test lambda_min(T), T = rho1^{-1/2} F2 rho1^{-1/2}, for w = 1 and w = 0 with finer / wider grids."""
import numpy as np
from scipy import integrate
w = 1.0
def K(x, y):   # P_a(a+x, a+y) with w = 5a
    m, M = min(x, y), max(x, y); u, v = np.sqrt(w + M), np.sqrt(w + M + 4*m)
    return (m*m*(w + m + 3*M) + 0.5*M*(M - m)*(v - u)**2) / 10
def rho0(x): return x * np.sqrt((x + w) * (5*x + w)) / 5
def rho1(x): return (17*x**3 + 33*x**2*w + 21*x*w**2 + 3*w**3) / (5 * (x + w)**1.5 * (5*x + w)**1.5)
def F2(x, y):
    m, M = min(x, y), max(x, y)
    num = 42*M**2*m**2 + 15*M**2*m*w + M**2*w**2 + 18*M*m**3 + 78*M*m**2*w + 26*M*m*w**2 + 2*M*w**3 + 24*m**3*w + 34*m**2*w**2 + 11*m*w**3 + w**4
    return 4 * num / (5 * (M + w)**1.5 * (M + 4*m + w)**3.5)
def F1(x, y):  # smooth part of d_x d_y K, by finite differences of K off the diagonal
    m, M = min(x, y), max(x, y); h = 1e-4 * min(m, M - m) if M > m else 1e-4 * m
    return (K(m + h, M + h) - K(m + h, M - h) - K(m - h, M + h) + K(m - h, M - h)) / (4 * h * h)
for (x, y) in [(0.3, 0.7), (1.0, 2.5), (0.2, 4.0)]:
    lhs = K(x, y)
    rhs = integrate.quad(rho0, 0, min(x, y))[0] + integrate.dblquad(lambda t, s: F1(s, t) if abs(s - t) > 1e-6 else F1(s, t + 2e-6), 0, x, 0, y, epsabs=1e-10)[0]
    l1 = F1(x, y)
    r1 = integrate.quad(rho1, 0, min(x, y))[0] + integrate.dblquad(lambda t, s: F2(s, t), 0, x, 0, y, epsabs=1e-11)[0]
    print(f"(x,y)=({x},{y}): K={lhs:.8f} reconstruction={rhs:.8f} | F1={l1:.6f} reconstruction={r1:.6f}", flush=True)
for wv in (1.0, 0.0):
    for N, lo, hi in [(1200, 1e-10, 1e10), (1600, 1e-12, 1e12)]:
        t = np.linspace(np.log(lo), np.log(hi), N); x = np.exp(t); dx = x * (t[1] - t[0])
        w = wv
        Fm = np.array([[F2(a, b) for b in x] for a in x]); r = np.array([rho1(a) for a in x])
        T = Fm * np.sqrt(np.outer(dx, dx)) / np.sqrt(np.outer(r, r))
        ev = np.linalg.eigvalsh(T)
        print(f"w={wv} N={N} [{lo:g},{hi:g}]: lambda_min(T) = {ev[0]:+.5f}   lambda_max = {ev[-1]:+.4f}", flush=True)
