import sympy as sp, random
from mpmath import mp, mpf, sqrt, acos, log, exp, diff
import cond_all as C
mp.dps = 40
def Qn(w, b, g):
    R = sqrt((w + g) * (w + g + 4 * b)); return w + b + 3 * g + 4 * g * (g - b) / (w + g + 2 * b + R)
def rhon(w, b, g): return (b / g) * Qn(w, b, g) / sqrt((w + 4 * b) * (w + 4 * g))
exprs = {k: C.cond[k]() for k in ("ii", "iii", "v2", "v1")}
random.seed(9); worst = 0
for t in range(5):
    w = mpf(random.choice([0, 0.3, 2, 7])); b = mpf(random.uniform(0.05, 3)); g = b * mpf(random.uniform(1.01, 30))
    Rv, Sv = sqrt((w + g) * (w + g + 4 * b)), sqrt((w + 4 * b) * (w + 4 * g)); r = rhon(w, b, g); Q = Qn(w, b, g)
    v = {k: mpf(str(sp.N(e.subs({C.w: w, C.b: b, C.g: g, C.R: Rv, C.S: Sv}), 30))) for k, e in exprs.items()}
    pred = {"ii": -diff(lambda gg: log(rhon(w, b, gg)), g) * g * Q * (w + 4 * g),
            "iii": diff(lambda bb: log(rhon(w, bb, g)), b) * b * Q * (w + 4 * b),
            "v2": -diff(lambda tt: acos(rhon(w, b, exp(tt))), log(g), 2) * Sv**3 * (1 - r * r) ** mpf(1.5),
            "v1": -diff(lambda tt: acos(rhon(w, exp(tt), g)), log(b), 2) * Sv**3 * (1 - r * r) ** mpf(1.5)}
    rel = max(abs(v[k] / pred[k] - 1) for k in v); worst = max(worst, rel)
print("max relative discrepancy between certified expressions and their predicted values:", mp.nstr(worst, 3))
