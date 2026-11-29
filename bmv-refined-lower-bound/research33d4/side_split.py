"""Restricted attribution (centre = smallest or largest vertex only): needs, for 0 < a < b < c,
   sqrt(D(b,b,a) D(c,c,a)) + sqrt(D(a,a,c) D(b,b,c)) >= D(a,b,c)   (Hagele's sum without the middle-centre term)."""
import numpy as np
from math import comb
from scipy.optimize import minimize
def h(n, a, b, c):
    s = 0.0
    for i in range(n + 1):
        for j in range(n + 1 - i): s += a**i * b**j * c**(n - i - j)
    return s
def D(n, a, b, c): return h(n, a, b, c) / comb(n + 2, 2) - (a * b * c) ** (n / 3)
rng = np.random.default_rng(0)
for n in (3, 4, 5, 6, 9, 12):
    worst = np.inf; arg = None
    for t in range(20000):
        a, b = np.sort(rng.uniform(0, 1, 2)); c = 1.0
        if b - a < 1e-6 or c - b < 1e-6: continue
        lhs = np.sqrt(D(n, b, b, a) * D(n, c, c, a)) + np.sqrt(D(n, a, a, c) * D(n, b, b, c))
        r = lhs / D(n, a, b, c) - 1
        if r < worst: worst, arg = r, (a, b)
    print(f"n={n}: min over a<b<1 of (two-extreme-centre sum)/D - 1 = {worst:+.4e} at (a,b)=({arg[0]:.4f},{arg[1]:.4f})", flush=True)
