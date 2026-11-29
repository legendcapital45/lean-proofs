"""Which explicit one-sided choice leaves a PSD forced kernel?  (n = 3)
explicit centre kernels (all manifestly PSD):
  min-centre (neighbours b,c > a):  (b-a)(c-a) * m(a; b, c)/10 with diagonal m = a + 4b
  max-centre (neighbours a,b < c):  (c-a)(c-b) * m(c; a, b)/10 with diagonal m = c + 4a
  m = 'rank1':    sqrt(diag(b) diag(c))
      'brown':    centre + 4*min(b,c)           (Brownian, PSD)
      'harm':     centre + 4*2bc/(b+c)          (harmonic mean kernel, PSD)"""
import numpy as np
def D(x, y, z): return (x**3 + y**3 + z**3 + x*x*y + x*x*z + y*y*x + y*y*z + z*z*x + z*z*y - 9*x*y*z) / 10
def m(kind, ctr, u, v):
    if kind == "rank1": return np.sqrt((ctr + 4*u) * (ctr + 4*v))
    if kind == "brown": return ctr + 4*min(u, v)
    if kind == "harm": return ctr + 4*(2*u*v/(u+v) if u + v > 0 else 0.0)
def Pexp(kind, a, b, c): return (b - a) * (c - a) * m(kind, a, b, c) / 10
def Nexp(kind, c, a, b): return (c - a) * (c - b) * m(kind, c, a, b) / 10
rng = np.random.default_rng(12)
def test(Kfun, sampler, trials=3000):
    worst = np.inf
    for t in range(trials):
        pts = sampler(rng.integers(2, 9))
        M = np.array([[Kfun(p, q) for q in pts] for p in pts]); dg = np.sqrt(np.clip(np.diag(M), 1e-300, None))
        worst = min(worst, np.linalg.eigvalsh(M / np.outer(dg, dg))[0])
    return worst
above = lambda N: 1 + np.exp(rng.uniform(-6, 4, N)); below = lambda N: rng.uniform(0, 1, N) ** rng.uniform(0.3, 4)
for kind in ("rank1", "brown", "harm"):
    # N explicit, P forced on (1, inf) with a = 1
    Pf = lambda u, v, k=kind: D(1.0, min(u, v), max(u, v)) - Nexp(k, max(u, v), 1.0, min(u, v))
    # P explicit, N forced on (0, 1) with c = 1
    Nf = lambda u, v, k=kind: D(min(u, v), max(u, v), 1.0) - Pexp(k, min(u, v), max(u, v), 1.0)
    print(f"max-centre explicit '{kind}' -> forced min-centre kernel: min eig {test(Pf, above):+.3e}   |   "
          f"min-centre explicit '{kind}' -> forced max-centre kernel: min eig {test(Nf, below):+.3e}", flush=True)
