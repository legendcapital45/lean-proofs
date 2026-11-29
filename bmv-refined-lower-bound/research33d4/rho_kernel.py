"""Sufficient condition for E_{n,3} in EVERY dimension d (Schur-product route):
For diagonal A, E = sum_{ijk} D(a_i,a_j,a_k) B_ij B_jk B_ki.  Split D(x,y,z) = Th_x(y,z) + Th_y(z,x) + Th_z(x,y) with
Th_x(y,z) = g_x(y) g_x(z) rho(x,y,z),  g_x(y) = sqrt(D(y,y,x)),  rho = D / S,
S(x,y,z) = sqrt(D(y,y,x)D(z,z,x)) + sqrt(D(x,x,y)D(z,z,y)) + sqrt(D(x,x,z)D(y,y,z))  (Hagele's sum, S >= D).
Then E = 3 sum_i b_i^* (Th^{(i)} o B) b_i >= 0 whenever every matrix [rho(a_i; a_j, a_k)]_{j,k != i} is PSD.
For d = 3 this is Hagele's condition rho <= 1.  Test: is (y,z) -> rho(1,y,z) a PSD kernel on (0,inf) minus {1}?"""
import numpy as np
from math import comb
rng = np.random.default_rng(5)
def h(n, a, b, c):
    # complete homogeneous symmetric polynomial h_n(a,b,c)
    s = 0.0
    for i in range(n + 1):
        for j in range(n + 1 - i): s += a**i * b**j * c**(n - i - j)
    return s
def D(n, a, b, c): return h(n, a, b, c) / comb(n + 2, 2) - (a * b * c) ** (n / 3)
def rho(n, x, y, z):
    S = np.sqrt(D(n, y, y, x) * D(n, z, z, x)) + np.sqrt(D(n, x, x, y) * D(n, z, z, y)) + np.sqrt(D(n, x, x, z) * D(n, y, y, z))
    return D(n, x, y, z) / S
for n in (3, 4, 5, 6, 9):
    worst = np.inf; worst_pts = None
    for trial in range(3000):
        N = rng.integers(2, 7)
        kind = trial % 3
        if kind == 0: ys = rng.uniform(0.02, 3.0, N)
        elif kind == 1: ys = np.exp(rng.normal(0, 1.5, N))
        else: ys = 1 + rng.choice([-1, 1], N) * np.exp(rng.uniform(-6, 0, N)) * rng.uniform(0.1, 0.9, N)
        ys = ys[np.abs(ys - 1) > 1e-4]
        if len(ys) < 2: continue
        R = np.array([[1.0 if j == k else rho(n, 1.0, ys[j], ys[k]) for k in range(len(ys))] for j in range(len(ys))])
        ev = np.linalg.eigvalsh(R)[0]
        if ev < worst: worst, worst_pts = ev, ys
    print(f"n={n}: min eigenvalue of [rho(1; y_j, y_k)] over 3000 random point sets: {worst:+.4e}   at y = {np.round(np.sort(worst_pts), 4)}", flush=True)
