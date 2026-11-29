"""Exact certificates for the three-point reduction (n = 3), parametrisation with w >= 0 built in:
   normalise w + gamma = 1;  R = q, beta = (q^2-1)/4;  gamma = beta + (1-beta) Y  (so beta <= gamma <= 1, w = 1-gamma >= 0);
   q = 1 + (QM-1) X with QM = 2237/1000 > sqrt5 (for q > sqrt5 a thin sliver with w in [-0.0012, 0) near the corner
   w = 0, beta = gamma is included; none of the conditions is tight there).
Conditions (each must be >= 0):
 (ii)  Q (w + 6 gamma) - gamma (w+4gamma) dQ/dgamma          [=> rho13 <= rho12]
 (iii) Q (w + 2 beta) + beta (w+4beta) dQ/dbeta              [=> rho13 <= rho23]
 (v2)  S^3 * H2,  H = rho_tt (1-rho^2) + rho rho_t^2, t = log gamma   [arccos(rho) concave in log gamma]
 (v1)  S^3 * H1,  t = log beta                                        [arccos(rho) concave in log beta]
 rho = (beta/gamma) Q / S,  S = sqrt((w+4beta)(w+4gamma)),  Q = w+beta+3gamma+4gamma(gamma-beta)/(w+gamma+2beta+R),
 R = sqrt((w+gamma)(w+gamma+4beta)).  R, S are symbols; derivatives by the chain rule; R^2, S^2 reduced exactly."""
import sys, time, sympy as sp
from bern_tools import X, Y, certify_nonneg
w, b, g, R, S = sp.symbols("w b g R S", positive=True)
R2 = (w + g) * (w + g + 4 * b); S2 = (w + 4 * b) * (w + 4 * g)
Qe = w + b + 3 * g + 4 * g * (g - b) / (w + g + 2 * b + R)
def Dg(f): return sp.diff(f, g) + sp.diff(f, R) * (w + g + 2 * b) / R + sp.diff(f, S) * 2 * (w + 4 * b) / S
def Db(f): return sp.diff(f, b) + sp.diff(f, R) * 2 * (w + g) / R + sp.diff(f, S) * 2 * (w + 4 * g) / S
rho = (b / g) * Qe / S
def Hc(D, var):
    d = lambda f: var * D(f)
    r1 = d(rho); r2 = d(r1)
    return (r2 * (1 - rho**2) + rho * r1**2) * S**3
cond = {"ii": lambda: Qe * (w + 6 * g) - g * (w + 4 * g) * Dg(Qe),
        "iii": lambda: Qe * (w + 2 * b) + b * (w + 4 * b) * Db(Qe),
        "v2": lambda: Hc(Dg, g), "v1": lambda: Hc(Db, b)}
def reduce_sqrt(expr, sym, sq):
    """rational function in sym -> reduce numerator and denominator modulo sym^2 = sq; return (A + B sym)/(C + D sym)"""
    num, den = sp.fraction(sp.together(expr))
    def red(p):
        P = sp.Poly(sp.expand(p), sym); out = 0
        for (k,), c in P.terms(): out += c * sq**(k // 2) * sym**(k % 2)
        return sp.expand(out)
    return red(num), red(den)
QM = sp.Rational(2237, 1000)
q = 1 + (QM - 1) * X; bb = (q**2 - 1) / 4; gg = bb + (1 - bb) * Y; ww = 1 - gg
if __name__ == "__main__":
    which = sys.argv[1:] or list(cond)
    for name in which:
        t0 = time.time()
        e = cond[name]()
        nS, dS = reduce_sqrt(e, S, S2)
        # after S-reduction the S-odd parts must vanish (S appears only through rho*S^3 structure)
        for part, lab in ((nS, "num"), (dS, "den")):
            PS = sp.Poly(part, S)
            if PS.degree() > 0: print(f"  ({name}) {lab} still has S-linear part; handling as A + B S")
        nR, dR = reduce_sqrt(nS / dS, R, R2)
        sub = {w: ww, b: bb, g: gg, R: q}
        N = sp.together(nR.subs(sub, simultaneous=True)); Dd = sp.together(dR.subs(sub, simultaneous=True))
        e2 = sp.together(N / Dd); num, den = sp.fraction(e2)
        if num.has(S) or den.has(S): print(f"  ({name}) S remains!"); continue
        num = sp.expand(num); den = sp.factor(den)
        lead, facs = sp.factor_list(num)
        print(f"({name}) denominator {den}", flush=True)
        print(f"({name}) numerator: lead sign {sp.sign(lead)}, factors (total degree, mult): {[(sp.Poly(f, X, Y).total_degree(), m) for f, m in facs]}", flush=True)
        core = sp.Integer(1)
        for f, m in facs: core *= f**m
        ok, bad, deg = certify_nonneg(sp.sign(lead) * core, maxdepth=12)
        print(f"({name}) core degree {deg}: certified boxes {ok}, failing {len(bad)} {bad[:4]}  ({time.time()-t0:.0f}s)", flush=True)
