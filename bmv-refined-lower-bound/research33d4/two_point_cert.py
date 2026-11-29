"""EXACT certificate of the 2-point condition of the explicit kernel (n = 3):
For w = 5a >= 0 and 0 <= beta <= gamma (beta = b-a, gamma = c-a):
     P_a(b,c)^2 <= P_a(b,b) P_a(c,c)   <=>   beta*Q <= gamma*sqrt((w+4beta)(w+4gamma)),
     Q = w + beta + 3gamma + 4gamma(gamma-beta)/(w+gamma+2beta+R),  R = sqrt((w+gamma)(w+gamma+4beta)) >= w+gamma.
Using R >= w+gamma:  Q <= Qp = w + beta + 3gamma + 2gamma(gamma-beta)/(w+gamma+beta), so it suffices that
     F = gamma^2 (w+4beta)(w+4gamma)(w+gamma+beta)^2 - beta^2 [ (w+beta+3gamma)(w+gamma+beta) + 2gamma(gamma-beta) ]^2 >= 0.
(P >= 0 is automatic since Q > 0.)  Homogeneous: set w = 1-gamma, beta = gamma*u, (gamma,u) in [0,1]^2.
Divide exactly by the factors vanishing on the boundary and check all Bernstein coefficients (exact rationals)."""
import sympy as sp
g, u = sp.symbols("g u")
w = 1 - g; b = g * u
F = g**2 * (w + 4*b) * (w + 4*g) * (w + g + b)**2 - b**2 * ((w + b + 3*g) * (w + g + b) + 2*g*(g - b))**2
F = sp.expand(F)
Ff = sp.factor(F)
print("F factored:", Ff)
# strip monomial/boundary factors
G = sp.Poly(sp.cancel(F / (g**2 * (1 - u))), g, u)
print("F / (g^2 (1-u)) exact:", sp.rem(sp.Poly(F, g, u), sp.Poly(g**2 * (1 - u), g, u)).is_zero, " degrees:", G.degree(g), G.degree(u))
def bernstein_min(P, dg, du, box=(0, 1, 0, 1), depth=0, maxdepth=8):
    g0, g1, u0, u1 = box
    # substitute g = g0 + (g1-g0) x, u = u0 + (u1-u0) y; coefficients in Bernstein basis of degree (dg,du)
    x, y = sp.symbols("x y")
    Q = sp.Poly(sp.expand(P.as_expr().subs({g: g0 + (g1 - g0) * x, u: u0 + (u1 - u0) * y}, simultaneous=True)), x, y)
    co = {(i, j): Q.coeff_monomial(x**i * y**j) for i in range(dg + 1) for j in range(du + 1)}
    from math import comb
    bc = []
    for k in range(dg + 1):
        for l in range(du + 1):
            s = sum(sp.Rational(comb(k, i), comb(dg, i)) * sp.Rational(comb(l, j), comb(du, j)) * co[(i, j)] for i in range(k + 1) for j in range(l + 1))
            bc.append(s)
    mn = min(bc)
    if mn >= 0: return [(box, mn)], []
    if depth >= maxdepth: return [], [(box, mn)]
    gm, um = (g0 + g1) / 2, (u0 + u1) / 2
    ok, bad = [], []
    for bb in [(g0, gm, u0, um), (gm, g1, u0, um), (g0, gm, um, u1), (gm, g1, um, u1)]:
        o, b_ = bernstein_min(P, dg, du, bb, depth + 1, maxdepth); ok += o; bad += b_
    return ok, bad
ok, bad = bernstein_min(G, G.degree(g), G.degree(u), (sp.Integer(0), sp.Integer(1), sp.Integer(0), sp.Integer(1)))
print(f"boxes with all Bernstein coefficients >= 0: {len(ok)}; failing boxes: {len(bad)}")
print("min coefficient over certified boxes:", min(m for _, m in ok))
