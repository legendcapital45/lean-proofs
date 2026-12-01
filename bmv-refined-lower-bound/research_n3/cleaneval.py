"""Evaluation of the (n,3) kernel quantities from the cancellation-free forms, in float64 (design) or in rigorous
vectorised interval arithmetic (ivec.IV).

  F2hat(alpha,beta) = Pol(alpha,beta) - sum_k C(2,k) U_k(alpha) V_k(beta)    (c = 1, alpha <= beta, cube-root vars)
  Pol(alpha,beta)   = Ph(alpha^3, beta^3) - K_n alpha^n beta^(n-6),  Ph from the h_n part (a polynomial),
                      K_n = ((n/3)(n/3-1))^2   (the (abc)^{n/3} part)
  U_k, V_k, rho1hat : clean forms (N0 + N1 S)/(d S^j),  S = sqrt(Q1(1,T)).
Kernel in log coordinates (homogeneity), for the Schur bound at centre a = w' and offsets 1, e^u:
  Phi(w',u) = c^{n-4} F2hat(alpha,beta) e^{u/2} / sqrt(rho1(w';x1) rho1(w';x2)),  rho1(a;x) = x^{n-3} rho1hat((a/x)^{1/3})."""
import functools
from fractions import Fraction
import numpy as np, sympy as sp, flint
from flint import arb
import clean_forms as CF, separable as Sep, kernel_n as KN
from ivec import IV
import tables_n as TN

A, B, C = KN.A, KN.B, KN.C
T = CF.T


def _arb_iv(c):
    """rigorous float interval of a sympy constant via Arb"""
    if c == 0:
        return IV.point(0.0)
    if c.is_Rational:
        return IV.const(c)
    f = sp.lambdify((), c, **TN.LAMB)
    old = flint.ctx.prec
    flint.ctx.prec = 200
    try:
        v = f()
    finally:
        flint.ctx.prec = old
    lo, hi = v.lower(), v.upper()
    lo = float(lo.mid()) if hasattr(lo, "mid") else float(lo)
    hi = float(hi.mid()) if hasattr(hi, "mid") else float(hi)
    return IV(np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf))


def _coeffs(expr):
    expr = sp.expand(expr)
    if expr == 0:
        return None
    P = sp.Poly(expr, T)
    return [P.coeff_monomial(T**k) for k in range(P.degree() + 1)]


class Clean:
    def __init__(self, form):
        N0, N1, dT, j, Q1 = form
        self.c = {k: _coeffs(e) for k, e in (("n0", N0), ("n1", N1), ("d", sp.expand(dT)), ("q", Q1))}
        self.j = j
        self.civ = {k: (None if v is None else [_arb_iv(x) for x in v]) for k, v in self.c.items()}
        self.cfl = {k: (None if v is None else np.array([float(sp.N(x, 30)) for x in v])) for k, v in self.c.items()}

    @staticmethod
    def _hiv(cs, x):
        out = cs[-1] * IV.point(np.ones_like(x.lo))
        for c in reversed(cs[:-1]):
            out = out * x + c
        return out

    def iv(self, x):
        S = self._hiv(self.civ["q"], x).sqrt()
        num = None
        if self.civ["n0"] is not None:
            num = self._hiv(self.civ["n0"], x)
        if self.civ["n1"] is not None:
            t = self._hiv(self.civ["n1"], x) * S
            num = t if num is None else num + t
        den = self._hiv(self.civ["d"], x)
        for _ in range(self.j):
            den = den * S
        return num / den

    def fl(self, x):
        x = np.asarray(x, float)
        S = np.sqrt(np.polyval(self.cfl["q"][::-1], x))
        num = 0.0
        if self.cfl["n0"] is not None:
            num = num + np.polyval(self.cfl["n0"][::-1], x)
        if self.cfl["n1"] is not None:
            num = num + np.polyval(self.cfl["n1"][::-1], x) * S
        return num / (np.polyval(self.cfl["d"][::-1], x) * S**self.j)


@functools.lru_cache(None)
def model(n):
    F = CF.forms(n)
    U = [Clean(F[f"U{k}"]) for k in range(3)]
    V = [Clean(F[f"V{k}"]) for k in range(3)]
    rho = Clean(CF.rho_form(n))
    # Pol: h-part polynomial in (a, b) = (A^3, B^3) at c = 1, and the product part K_n A^n B^(n-6)
    a, b = sp.symbols("a b", nonnegative=True)
    c = sp.symbols("c", positive=True)
    hn = sum(a**i * b**j * c**(n - i - j) for i in range(n + 1) for j in range(n + 1 - i)) / sp.binomial(n + 2, 2)
    Ph = sp.expand(sp.diff(hn, b, 2, c, 2).subs(c, 1))
    Kn = (sp.Rational(n, 3) * (sp.Rational(n, 3) - 1))**2
    Pp = sp.Poly(Ph, a, b)
    return dict(U=U, V=V, rho=rho, Ph=[(int(i), int(j), co) for (i, j), co in Pp.terms()], Kn=Kn, n=n)


def pol_iv(m, al, be):
    n = m["n"]
    a3, b3 = al ** 3, be ** 3
    out = IV.point(np.zeros_like(al.lo))
    for i, j, co in m["Ph"]:
        out = out + IV.const(co) * (a3 ** i) * (b3 ** j)
    if m["Kn"] != 0:
        if n >= 6:
            prod = (al ** n) * (be ** (n - 6))
        else:
            r = al / be                                      # alpha <= beta, so r in [0,1]
            prod = (r ** (6 - n)) * (al ** (2 * n - 6))
        out = out - IV.const(m["Kn"]) * prod
    return out


def pol_fl(m, al, be):
    n = m["n"]; al = np.asarray(al, float); be = np.asarray(be, float)
    out = 0.0
    for i, j, co in m["Ph"]:
        out = out + float(co) * al ** (3 * i) * be ** (3 * j)
    if m["Kn"] != 0:
        out = out - float(m["Kn"]) * (al ** n) * be ** (n - 6.0)
    return out


def F2hat_iv(m, al, be):
    s = pol_iv(m, al, be)
    for k, w in ((0, 1), (1, 2), (2, 1)):
        s = s - IV.const(w) * m["U"][k].iv(al) * m["V"][k].iv(be)
    return s


def F2hat_fl(m, al, be):
    s = pol_fl(m, al, be)
    for k, w in ((0, 1), (1, 2), (2, 1)):
        s = s - w * m["U"][k].fl(al) * m["V"][k].fl(be)
    return s
