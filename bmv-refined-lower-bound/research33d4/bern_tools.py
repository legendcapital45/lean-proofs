"""Exact Bernstein positivity on [0,1]^2 with adaptive subdivision (sympy/fractions)."""
import sympy as sp
from math import comb
from fractions import Fraction as Fr
X, Y = sp.symbols("X Y")
def poly_coeffs(P):
    Pp = sp.Poly(sp.expand(P), X, Y)
    return {m: Fr(int(sp.Rational(c).p), int(sp.Rational(c).q)) for m, c in Pp.terms()}, Pp.degree(X), Pp.degree(Y)
def restrict(co, dx, dy, x0, x1, y0, y1):
    """coefficients of P(x0+(x1-x0)s, y0+(y1-y0)t) in powers of s,t"""
    out = {}
    for (i, j), c in co.items():
        for k in range(i + 1):
            ck = Fr(comb(i, k)) * x0 ** (i - k) * (x1 - x0) ** k
            if ck == 0: continue
            for l in range(j + 1):
                cl = Fr(comb(j, l)) * y0 ** (j - l) * (y1 - y0) ** l
                if cl == 0: continue
                out[(k, l)] = out.get((k, l), Fr(0)) + c * ck * cl
    return out
def bern(co, dx, dy):
    bc = {}
    for k in range(dx + 1):
        for l in range(dy + 1):
            bc[(k, l)] = sum(Fr(comb(k, i), comb(dx, i)) * Fr(comb(l, j), comb(dy, j)) * co.get((i, j), Fr(0))
                             for i in range(k + 1) for j in range(l + 1))
    return bc
def certify_nonneg(P, maxdepth=10, allow_zero_corners=True):
    co, dx, dy = poly_coeffs(P)
    todo = [(Fr(0), Fr(1), Fr(0), Fr(1), 0)]; ok = 0; bad = []
    while todo:
        x0, x1, y0, y1, dep = todo.pop()
        bc = bern(restrict(co, dx, dy, x0, x1, y0, y1), dx, dy)
        mn = min(bc.values())
        if mn >= 0:
            ok += 1; continue
        if dep >= maxdepth: bad.append(((x0, x1, y0, y1), float(mn))); continue
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        todo += [(x0, xm, y0, ym, dep + 1), (xm, x1, y0, ym, dep + 1), (x0, xm, ym, y1, dep + 1), (xm, x1, ym, y1, dep + 1)]
    return ok, bad, (dx, dy)
