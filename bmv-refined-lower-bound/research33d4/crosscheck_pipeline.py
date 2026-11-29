"""Cross-check: the symbolic expressions certified in cond_all.py agree (in sign and value) with direct numerics:
 (ii)/(iii) vs finite differences of log rho; (v1)/(v2) H*S^3 vs finite-difference second derivatives of arccos(rho)."""
import sympy as sp, random
from mpmath import mp, mpf, sqrt, acos, log, exp, diff
import cond_all as C
mp.dps = 40
def Qn(w, b, g):
    R = sqrt((w + g) * (w + g + 4 * b)); return w + b + 3 * g + 4 * g * (g - b) / (w + g + 2 * b + R)
def rhon(w, b, g): return (b / g) * Qn(w, b, g) / sqrt((w + 4 * b) * (w + 4 * g))
exprs = {k: C.cond[k]() for k in ("ii", "iii", "v2", "v1")}
random.seed(3)
for t in range(6):
    w = mpf(random.choice([0, 0.3, 2, 7])); b = mpf(random.uniform(0.05, 3)); g = b * mpf(random.uniform(1.01, 30))
    Rv, Sv = sqrt((w + g) * (w + g + 4 * b)), sqrt((w + 4 * b) * (w + 4 * g))
    vals = {k: sp.N(e.subs({C.w: w, C.b: b, C.g: g, C.R: Rv, C.S: Sv}), 25) for k, e in exprs.items()}
    # direct numerics
    d_ii = -diff(lambda gg: log(rhon(w, b, gg)), g) * g      # (ii) <=> d/dg log rho <= 0 ; positive multiple
    d_iii = diff(lambda bb: log(rhon(w, bb, g)), b) * b       # (iii) <=> d/db log rho >= 0
    th2 = -diff(lambda tt: acos(rhon(w, b, exp(tt))), log(g), 2)   # (v2) <=> -theta'' >= 0
    th1 = -diff(lambda tt: acos(rhon(w, exp(tt), g)), log(b), 2)   # (v1)
    print(f"w={float(w):4.1f} b={float(b):.3f} g={float(g):8.3f} | ii: sym {float(vals['ii']):+.3e} fd {float(d_ii):+.3e} | iii: sym {float(vals['iii']):+.3e} fd {float(d_iii):+.3e} | v2: sym {float(vals['v2']):+.3e} fd {float(th2):+.3e} | v1: sym {float(vals['v1']):+.3e} fd {float(th1):+.3e}")
