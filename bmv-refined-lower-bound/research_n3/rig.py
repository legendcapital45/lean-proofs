"""Rigorous building blocks for the (n,3) proof, shared by partA_n.py, partB_n.py and partC_n.py.

Everything is evaluated from the cancellation-free clean forms (clean_forms.py / cleaneval.py):
  F2hat(alpha,beta) = Pol(alpha,beta) - sum_k C(2,k) U_k(alpha) V_k(beta),   0 <= alpha <= beta <= 1,
  rho1hat(tau)      = rho1(a = tau^3; x = 1),
in any of three arithmetics: ivec.IV (vectorised rigorous intervals), dualiv.Dual (intervals + first derivatives)
or Arb balls (python-flint).  Exponentials are only ever computed in Arb."""
import functools, numpy as np, sympy as sp, flint
from fractions import Fraction as Fr
from flint import arb
from ivec import IV
from dualiv import Dual, ivcbrt
from hdualiv import HDual
import cleaneval as CE

_dn = lambda x: np.nextafter(x, -np.inf)
_up = lambda x: np.nextafter(x, np.inf)


def arb_iv(a):
    """outward float64 enclosure of an Arb ball (or array of balls)"""
    if isinstance(a, (list, tuple, np.ndarray)):
        los, his = zip(*[_arb_lohi(x) for x in a])
        return IV(np.array(los), np.array(his))
    lo, hi = _arb_lohi(a)
    return IV(np.float64(lo), np.float64(hi))


def _arb_lohi(a):
    lo = float(a.lower()); hi = float(a.upper())
    return _dn(_dn(lo)), _up(_up(hi))


def exp_iv(xs, c=1):
    """IV enclosure of exp(c*x) for exact float nodes xs (Arb, 96 bits); c an exact rational (Fraction/int/str)"""
    old = flint.ctx.prec
    flint.ctx.prec = 96
    try:
        from fractions import Fraction
        c = Fraction(c)
        ca = arb(c.numerator) / arb(c.denominator)
        return arb_iv([(ca * arb(float(x))).exp() for x in np.asarray(xs, float)])
    finally:
        flint.ctx.prec = old                 # never leak the working precision to the caller


FASTPOLY = False     # set by partB_n.py with BMV_ORDER=2: Dual inputs also take the fast path below


def _horner_derivs(cs, X, order):
    """interval enclosures of p(x), p'(x) and p''(x)/2 for every x in X (IV), p = sum cs[k] x^k (IV coefficients):
    the simultaneous Horner recurrences  q2 <- q2 x + q1,  q1 <- q1 x + q0,  q0 <- q0 x + c_k"""
    q0 = cs[-1] * IV.point(np.ones_like(X.lo)); q1 = None; q2 = None
    for c in reversed(cs[:-1]):
        if order >= 2 and q1 is not None:
            q2 = q1 if q2 is None else q2 * X + q1
        if order >= 1:
            q1 = q0 if q1 is None else q1 * X + q0
        q0 = q0 * X + c
    z = IV.point(np.zeros_like(X.lo))
    return q0, (z if q1 is None else q1), (z if q2 is None else q2)


def horner(cs, x):
    if isinstance(x, HDual):
        # p(x(s,u)) by the chain rule: value p, gradient p' x_i, Hessian p'' x_i x_j + p' x_ij  (each factor an
        # interval enclosure over the box; about 6 interval operations per coefficient instead of an HDual product)
        p, d1, d2h = _horner_derivs(cs, x.v, 2)
        d2 = 2 * d2h
        return HDual(p, [d1 * gi for gi in x.g], {(i, j): d2 * (x.g[i] * x.g[j]) + d1 * hij for (i, j), hij in x.h.items()})
    if FASTPOLY and isinstance(x, Dual):
        p, d1, _ = _horner_derivs(cs, x.v, 1)
        return Dual(p, tuple(d1 * gi for gi in x.g))
    out = cs[-1]
    for c in reversed(cs[:-1]):
        out = x * out + c
    return out


def ev(cl, x):
    """clean form (N0 + N1 S)/(d S^j), S = sqrt(Q(x)), in IV or Dual arithmetic"""
    c = cl.civ
    S = horner(c["q"], x).sqrt()
    num = None
    if c["n0"] is not None:
        num = horner(c["n0"], x)
    if c["n1"] is not None:
        t = horner(c["n1"], x) * S
        num = t if num is None else num + t
    den = horner(c["d"], x)
    for _ in range(cl.j):
        den = den * S
    return num / den


class RModel:
    def __init__(self, n):
        self.n = n
        m = CE.model(n)
        self.U, self.V, self.rho = m["U"], m["V"], m["rho"]
        self.Ph = [(i, j, IV.const(co)) for i, j, co in m["Ph"]]
        self.Kn = IV.const(m["Kn"]) if m["Kn"] != 0 else None
        self.Knq = m["Kn"]
        self.imax = max(i for i, _, _ in self.Ph); self.jmax = max(j for _, j, _ in self.Ph)
        one, zero = IV.point(np.array([1.0])), IV.point(np.array([0.0]))
        self.V1 = [ev(v, one) for v in self.V]                     # V_k(1)
        self.U0 = [ev(u, zero) for u in self.U]                    # U_k(0)
        self.cn = ev(self.rho, zero)                               # c_n = rho1hat(0)
        self.kap0 = self.F2hat(zero, one)                          # kappa(0) = F2hat(0,1)

    def pol(self, al, be, alpha_zero=False):
        n = self.n
        b3 = be * be * be
        pb = [None, b3]
        for _ in range(2, self.jmax + 1):
            pb.append(pb[-1] * b3)
        if alpha_zero:
            pa = [None] + [0] * self.imax
        else:
            a3 = al * al * al
            pa = [None, a3]
            for _ in range(2, self.imax + 1):
                pa.append(pa[-1] * a3)
        out = None
        for i, j, co in self.Ph:
            if alpha_zero and i > 0:
                continue
            t = co
            if j > 0: t = pb[j] * t
            if i > 0: t = pa[i] * t
            out = t if out is None else out + t
        if self.Kn is not None and not alpha_zero:
            if n >= 6:
                prod = al ** n * (be ** (n - 6)) if n > 6 else al ** n
            else:
                r = al / be
                prod = (r ** (6 - n)) * (al ** (2 * n - 6))
            out = out - prod * self.Kn
        return out

    def F2hat(self, al, be, alpha_zero=False):
        s = self.pol(al, be, alpha_zero)
        for k, w in ((0, 1), (1, 2), (2, 1)):
            Uk = self.U0[k] if alpha_zero else ev(self.U[k], al)
            s = s - Uk * ev(self.V[k], be) * w
        return s

    def F2hat_b1(self, al):
        """F2hat(alpha, 1)"""
        s = self.pol(al, IV.point(np.ones_like(al.v.lo if hasattr(al, "v") else al.lo)))
        for k, w in ((0, 1), (1, 2), (2, 1)):
            s = s - ev(self.U[k], al) * self.V1[k] * w
        return s

    def rho1hat(self, t):
        return ev(self.rho, t)


@functools.lru_cache(None)
def rmodel(n):
    return RModel(n)


# ---------- subsets of vectorised enclosures (IV / Dual) ----------
def _bc(x, K):
    return np.broadcast_to(x, (K,))


def take(x, idx, K):
    if isinstance(x, IV):
        return IV(_bc(x.lo, K)[idx], _bc(x.hi, K)[idx])
    if isinstance(x, Dual):
        return Dual(take(x.v, idx, K), tuple(take(g, idx, K) for g in x.g))
    if isinstance(x, HDual):
        return HDual(take(x.v, idx, K), [take(g, idx, K) for g in x.g], {p: take(h, idx, K) for p, h in x.h.items()})
    raise TypeError(type(x))


def assemble(parts, K):
    """enclosure of length K from [(value, indices), ...] whose index sets partition range(K)"""
    assert sum(len(ix) for _, ix in parts) == K
    a = parts[0][0]
    if isinstance(a, IV):
        lo = np.full(K, np.nan); hi = np.full(K, np.nan)
        for v, ix in parts:
            lo[ix] = _bc(v.lo, len(ix)); hi[ix] = _bc(v.hi, len(ix))
        assert not (np.isnan(lo).any() or np.isnan(hi).any())
        return IV(lo, hi)
    if isinstance(a, HDual):
        return HDual(assemble([(v.v, ix) for v, ix in parts], K),
                     [assemble([(v.g[k], ix) for v, ix in parts], K) for k in range(len(a.g))],
                     {p: assemble([(v.h[p], ix) for v, ix in parts], K) for p in a.h})
    return Dual(assemble([(v.v, ix) for v, ix in parts], K),
                tuple(assemble([(v.g[k], ix) for v, ix in parts], K) for k in range(len(a.g))))


def upper(x):
    return (x.v if isinstance(x, (Dual, HDual)) else x).hi


def clip01(x):
    if isinstance(x, Dual):
        return Dual(clip01(x.v), x.g)
    if isinstance(x, HDual):                       # the exact value lies in [0, 1]: clip the value enclosure only
        return HDual(clip01(x.v), x.g, x.h)
    return IV(np.maximum(x.lo, 0.0), np.minimum(x.hi, 1.0))


import os as _os
SERIES3 = _os.environ.get("BMV_SERIES3", "0") == "1"   # third series (7/20 < beta <= 1/2, r0 = 3/4) instead of the clean forms
SERIES3_N1 = int(_os.environ.get("BMV_SERIES3_K", 100))  # its truncation: N1 = 2n + SERIES3_N1


@functools.lru_cache(None)
def series(n, which="small"):
    import series_n
    if which == "small":
        return series_n.Series(n)                                   # beta <= 1/8, r0 = 1/2, N1 = 2n + 26
    if which == "huge":                                             # beta <= 1/2, r0 = 3/4 (admissible by certified roots)
        return series_n.Series(n, N1=2 * n + SERIES3_N1, beta0=Fr(1, 2), r0=Fr(3, 4))
    return series_n.Series(n, N1=2 * n + 64, beta0=Fr(7, 20), r0=Fr(3, 5))


def _series_with_rem(n, al, be, alpha_zero, which="small"):
    S = series(n, which)
    r = None if alpha_zero else clip01(al / be)
    val = S.poly(r, be)
    E, Eb, Ea = S.rem(upper(be))
    if isinstance(val, HDual):
        # remainder rem(alpha(x), beta(x)): chain rule to second order with the bounds of rem.rem / rem.rem2
        Ebb, Eab, Eaa = S.rem2(upper(be))
        sym = lambda e: IV(-e, e)
        g = []
        for k in range(len(val.g)):
            gk = val.g[k] + be.g[k] * sym(Eb)
            if not alpha_zero:
                gk = gk + al.g[k] * sym(Ea)
            g.append(gk)
        h = {}
        for (i, j), hij in val.h.items():
            t = hij + (be.g[i] * be.g[j]) * sym(Ebb) + be.h[(i, j)] * sym(Eb)
            if not alpha_zero:
                t = t + (al.g[i] * be.g[j] + al.g[j] * be.g[i]) * sym(Eab) + (al.g[i] * al.g[j]) * sym(Eaa) \
                    + al.h[(i, j)] * sym(Ea)
            h[(i, j)] = t
        return HDual(val.v + sym(E), g, h)
    if isinstance(val, Dual):
        g = []
        for k in range(len(val.g)):
            gk = val.g[k] + be.g[k] * IV(-Eb, Eb)
            if not alpha_zero:
                gk = gk + al.g[k] * IV(-Ea, Ea)
            g.append(gk)
        return Dual(val.v + IV(-E, E), tuple(g))
    return val + IV(-E, E)


def F2hat_auto(M, al, be, alpha_zero=False):
    """F2hat from the cancellation-free series where beta <= 7/20 (short series for beta <= 1/8, long one above),
    from the clean forms elsewhere (n >= 5; n = 4 always uses the clean forms)"""
    if M.n < 5:
        return M.F2hat(al, be, alpha_zero)
    bhi = upper(be); K = len(bhi)
    b1, b2 = series(M.n, "small").beta0, series(M.n, "big").beta0
    if SERIES3:
        b3 = series(M.n, "huge").beta0
        groups = [("small", bhi <= b1), ("big", (bhi > b1) & (bhi <= b2)), ("huge", (bhi > b2) & (bhi <= b3)), ("clean", bhi > b3)]
    else:
        groups = [("small", bhi <= b1), ("big", (bhi > b1) & (bhi <= b2)), ("clean", bhi > b2)]
    parts = []
    for name, mask in groups:
        idx = np.nonzero(mask)[0]
        if len(idx) == 0: continue
        if len(idx) == K:
            a_, b_ = al, be
        else:
            a_ = None if alpha_zero else take(al, idx, K); b_ = take(be, idx, K)
        val = M.F2hat(a_, b_, alpha_zero) if name == "clean" else _series_with_rem(M.n, a_, b_, alpha_zero, name)
        if len(idx) == K: return val
        parts.append((val, idx))
    return assemble(parts, K)


# ---------- piecewise-linear functions (weights, rank-one comparison terms) ----------
class PLin:
    """v(x) = piecewise-linear interpolation of the float values ys at the dyadic nodes x0 + k dx (exact), 0 outside
    (ys[0] = ys[-1] = 0, so v is continuous)."""
    def __init__(self, x0, dx, ys):
        self.x0, self.dx = float(x0), float(dx); self.ys = np.asarray(ys, float)
        assert self.ys[0] == 0 and self.ys[-1] == 0
        self.L = len(self.ys); self.x1 = self.x0 + (self.L - 1) * self.dx
        d = (IV.point(self.ys[1:]) - IV.point(self.ys[:-1])) / IV.const(Fr(self.dx))   # slope of piece k (rigorous)
        self.sl_lo = np.concatenate([[0.0], d.lo, [0.0]]); self.sl_hi = np.concatenate([[0.0], d.hi, [0.0]])

    def _k(self, x):
        xc = np.clip(x, self.x0 - 2 * self.dx, self.x1 + 2 * self.dx)
        return xc, np.floor((xc - self.x0) / self.dx).astype(int)

    def point(self, x):
        """IV enclosure of v at float points x"""
        x = np.asarray(x, float)
        xc, k = self._k(x)
        inside = (k >= 0) & (k < self.L - 1)
        kk = np.clip(k, 0, self.L - 2)
        y0 = IV.point(self.ys[kk]); y1 = IV.point(self.ys[kk + 1])
        t = (IV.point(xc) - IV.point(self.x0 + kk * self.dx)) / IV.const(Fr(self.dx))
        v = y0 + (y1 - y0) * t
        return IV(np.where(inside, v.lo, 0.0), np.where(inside, v.hi, 0.0))

    def box(self, a, b):
        """(value enclosure, slope enclosure) of v over [a, b] (arrays; b - a < dx)"""
        a = np.asarray(a, float); b = np.asarray(b, float)
        va, vb = self.point(a), self.point(b)
        lo = np.minimum(va.lo, vb.lo); hi = np.maximum(va.hi, vb.hi)
        ac, ka = self._k(a); bc, _ = self._k(b)
        k = ka + 1                                                     # the only node that can lie strictly inside
        nd = self.x0 + k * self.dx
        ins = (k >= 0) & (k < self.L) & (nd > a) & (nd < b)
        yk = self.ys[np.clip(k, 0, self.L - 1)]
        lo = np.where(ins, np.minimum(lo, yk), lo); hi = np.where(ins, np.maximum(hi, yk), hi)
        kb = np.ceil((bc - self.x0) / self.dx).astype(int) - 1          # piece containing b from the left
        ia = np.clip(ka + 1, 0, self.L); ib = np.clip(kb + 1, 0, self.L)  # index shift: entry 0 = left of support
        s_lo = np.minimum(self.sl_lo[ia], self.sl_lo[ib]); s_hi = np.maximum(self.sl_hi[ia], self.sl_hi[ib])
        return IV(lo, hi), IV(s_lo, s_hi)

    def box2(self, a, b):
        """box(a, b) plus a mask that is True where no node lies strictly inside (a, b), i.e. where v is linear on
        [a, b] with the (thin) slope returned; there v is C^2 with zero second derivative (second-order Part B)"""
        val, sl = self.box(a, b)
        a = np.asarray(a, float); b = np.asarray(b, float)
        _, ka = self._k(a)
        k = ka + 1                                                     # the only node that can lie strictly inside
        nd = self.x0 + k * self.dx
        ins = (k >= 0) & (k < self.L) & (nd > a) & (nd < b)
        return val, sl, ~ins
