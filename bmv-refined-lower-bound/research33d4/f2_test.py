"""Is the smooth kernel F2(x,y) = F2~(min,max) PSD?  F2~ = -(1/10) d_m^2 d_M^2 [ M (M-m) sqrt((w+M)(w+M+4m)) ].
If yes: K = int int (rho0 delta + int int (rho1 delta + F2)) with rho0, rho1 > 0  =>  K PSD for all point sets."""
import sympy as sp, numpy as np
m, M, w = sp.symbols("m M w", positive=True)
G = -M * (M - m) * sp.sqrt((w + M) * (w + M + 4 * m)) / 10
F2 = sp.simplify(sp.diff(G, m, 2, M, 2))
print("F2~ =", sp.factor(F2))
f = sp.lambdify((m, M, w), F2, "numpy")
def ker(x, y, wv): lo, hi = min(x, y), max(x, y); return f(lo, hi, wv) if lo < hi else f(lo, hi * (1 + 1e-12) + 1e-15, wv)
rng = np.random.default_rng(0)
for wv in (0.0, 1.0, 10.0):
    worst = np.inf
    for t in range(3000):
        pts = np.exp(rng.uniform(-6, 6, rng.integers(2, 9)))
        Km = np.array([[ker(x, y, wv) for y in pts] for x in pts]); dg = np.sqrt(np.abs(np.diag(Km)))
        worst = min(worst, np.linalg.eigvalsh(Km / np.outer(dg, dg))[0])
    pts = np.geomspace(1e-3, 1e3, 150)
    Km = np.array([[ker(x, y, wv) for y in pts] for x in pts]); dg = np.sqrt(np.abs(np.diag(Km)))
    print(f"w={wv}: F2 random sets min eig {worst:+.3e}; grid min eig {np.linalg.eigvalsh(Km/np.outer(dg,dg))[0]:+.3e}; diag sign min {np.diag(Km).min():+.3e}", flush=True)
