"""Exact certificates for the monotonicity conditions (ii), (iii) of the kernel correlation (n = 3).
Parametrisation (homogeneity w + gamma = 1):  R = q,  beta = (q^2-1)/4,  gamma = (mu^2-1)/4,  w = 1 - gamma,
1 <= q <= mu <= MU (MU = 2237/1000 > sqrt5 covers w >= 0; a sliver with w in [-0.001, 0) is also covered),
mu = 1 + (MU-1) X,  q = 1 + (mu-1) Y,  (X,Y) in [0,1]^2.
 (ii)  gamma (w+4gamma) Q_gamma <= Q (w + 6 gamma)
 (iii) Q (w + 2 beta) + beta (w + 4 beta) Q_beta >= 0
with Q = w + beta + 3gamma + gamma(gamma-beta)(w+gamma+2beta-R)/beta^2  (= ... + 4gamma(gamma-beta)/(w+gamma+2beta+R)),
derivatives taken with R = sqrt((w+gamma)(w+gamma+4beta)) as a function of (beta, gamma)."""
import sympy as sp, time
from bern_tools import X, Y, certify_nonneg
w_, b_, g_ = sp.symbols("w b g", positive=True)
R_ = sp.sqrt((w_ + g_) * (w_ + g_ + 4 * b_))
Qe = w_ + b_ + 3 * g_ + 4 * g_ * (g_ - b_) / (w_ + g_ + 2 * b_ + R_)
cond = {"ii": Qe * (w_ + 6 * g_) - g_ * (w_ + 4 * g_) * sp.diff(Qe, g_),
        "iii": Qe * (w_ + 2 * b_) + b_ * (w_ + 4 * b_) * sp.diff(Qe, b_)}
MU = sp.Rational(2237, 1000)
mu = 1 + (MU - 1) * X; q = 1 + (mu - 1) * Y
sub = {w_: 1 - (mu**2 - 1) / 4, b_: (q**2 - 1) / 4, g_: (mu**2 - 1) / 4}
for name, expr in cond.items():
    t0 = time.time()
    e = expr.subs(sub, simultaneous=True)
    e = e.subs(sp.sqrt((1 - (mu**2 - 1) / 4 + (mu**2 - 1) / 4) * (1 - (mu**2 - 1) / 4 + (mu**2 - 1) / 4 + (q**2 - 1))), q)
    e = sp.together(sp.simplify(e))
    num, den = sp.fraction(e)
    num = sp.factor(sp.expand(num)); den = sp.factor(sp.expand(den))
    print(f"({name}) numerator factors: {sp.factor_list(num)[1][:6]} ...", flush=True)
    print(f"({name}) denominator: {den}", flush=True)
    # strip factors that are manifestly positive on the box, keep the core polynomial
    sign = 1; core = sp.Integer(1); stripped = []
    for f, mult in sp.factor_list(num)[1]:
        if f.free_symbols <= {X, Y} and sp.Poly(f, X, Y).total_degree() <= 1:
            stripped.append((f, mult)); continue
        core *= f**mult
    lead = sp.factor_list(num)[0]
    print(f"({name}) leading constant {lead}, stripped linear factors {stripped}", flush=True)
    ok, bad, deg = certify_nonneg(core * sp.sign(lead))
    print(f"({name}) core degree {deg}: certified boxes {ok}, failing {len(bad)} {bad[:3]}  ({time.time()-t0:.0f}s)", flush=True)
