"""Side-split Schur certificate for E_{n,3} in all dimensions.
For a < b < c put s1 = sqrt(D(b,b,a)D(c,c,a)) (centre a = min), s2 = sqrt(D(a,a,c)D(b,b,c)) (centre c = max),
r = D(a,b,c)/(s1+s2) in [0,1].  Attribute r*s1 to centre a and r*s2 to centre c.  Sufficient for all d:
  P-kernel: for fixed a, (b,c) -> r(a, min(b,c), max(b,c)) is PSD on (a, inf);
  N-kernel: for fixed c, (a,b) -> r(min(a,b), max(a,b), c) is PSD on (0, c).
By homogeneity take a = 1 (P) and c = 1 (N)."""
import numpy as np
from math import comb
def h(n, a, b, c):
    s = 0.0
    for i in range(n + 1):
        for j in range(n + 1 - i): s += a**i * b**j * c**(n - i - j)
    return s
def D(n, a, b, c): return h(n, a, b, c) / comb(n + 2, 2) - (a * b * c) ** (n / 3)
def r(n, a, b, c):
    s1 = np.sqrt(D(n, b, b, a) * D(n, c, c, a)); s2 = np.sqrt(D(n, a, a, c) * D(n, b, b, c))
    return D(n, a, b, c) / (s1 + s2)
rng = np.random.default_rng(11)
for n in (3, 4, 5, 6, 9):
    wP = wN = np.inf
    for trial in range(2500):
        N = rng.integers(2, 8)
        # P side: points in (1, inf)
        ys = 1 + np.exp(rng.uniform(-7, 3, N))
        R = np.array([[1.0 if j == k else r(n, 1.0, min(ys[j], ys[k]), max(ys[j], ys[k])) for k in range(N)] for j in range(N)])
        wP = min(wP, np.linalg.eigvalsh(R)[0])
        # N side: points in (0, 1)
        xs = 1 - np.exp(rng.uniform(-7, 0, N)) * rng.uniform(0.05, 1, N)
        xs = np.clip(xs, 1e-6, 1 - 1e-7)
        R = np.array([[1.0 if j == k else r(n, min(xs[j], xs[k]), max(xs[j], xs[k]), 1.0) for k in range(N)] for j in range(N)])
        wN = min(wN, np.linalg.eigvalsh(R)[0])
    print(f"n={n}: min eig of P-kernel matrices {wP:+.3e};  of N-kernel matrices {wN:+.3e}", flush=True)
