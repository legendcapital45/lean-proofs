"""Second-order automatic differentiation over vectorised rigorous intervals (ivec.IV).

An HDual holds enclosures of a value v, of the gradient g[i] and of the Hessian h[(i, j)], i <= j, of a function of
K box variables.  If the inputs enclose the variables, their derivatives and their second derivatives at every point
of a box, then after any sequence of the operations below (v, g, h) enclose (f, grad f, Hess f) at every point of the
box.  Every rule is the exact Leibniz / chain rule, evaluated in interval arithmetic:
    (a b)_ij  = a_ij b + a_i b_j + a_j b_i + a b_ij
    (a / b)   = q:   q_i = (a_i - q b_i) / b,      q_ij = (a_ij - q_i b_j - q_j b_i - q b_ij) / b
    sqrt(a)   = s:   s_i = a_i / (2 s),            s_ij = (a_ij - 2 s_i s_j) / (2 s)
    cbrt(a)   = c:   c_i = a_i / (3 c^2),          c_ij = (a_ij - 6 c c_i c_j) / (3 c^2)
(each identity holds pointwise, so its interval evaluation on enclosures of the pointwise quantities encloses the
pointwise left-hand side).

Use: with the box enclosure H of Hess f, the thin value f(m) and gradient grad f(m) at the box midpoint m,
    f(x) in f(m) + grad f(m).(x - m) + 1/2 (x - m)^T H (x - m)        for every x in the box
(Taylor's theorem with the Lagrange remainder on the segment [m, x], which lies in the box).  The first-order mean-value
form f(m) + G.(x - m), with G a box enclosure of grad f, loses O(h) to interval dependency in G; here that loss moves
to the O(h^2) Hessian term."""
import numpy as np
from ivec import IV
from dualiv import ivcbrt


def _pairs(K):
    return [(i, j) for i in range(K) for j in range(i, K)]


class HDual:
    __slots__ = ("v", "g", "h")

    def __init__(self, v, g, h):
        self.v = v; self.g = tuple(g); self.h = dict(h)      # v: IV; g: K IVs; h: {(i, j): IV}, i <= j

    @property
    def K(self):
        return len(self.g)

    @staticmethod
    def var(v, g, h):
        return HDual(v, g, h)

    @staticmethod
    def const(c, K):
        c = c if isinstance(c, IV) else IV.const(c) if not isinstance(c, float) else IV.point(c)
        z = IV.point(0.0)
        return HDual(c, [z] * K, {p: z for p in _pairs(K)})

    # ---------- linear operations ----------
    def __add__(self, o):
        if not isinstance(o, HDual):
            return HDual(self.v + o, self.g, self.h)
        return HDual(self.v + o.v, [a + b for a, b in zip(self.g, o.g)], {p: self.h[p] + o.h[p] for p in self.h})

    __radd__ = __add__

    def __neg__(self):
        return HDual(-self.v, [-a for a in self.g], {p: -x for p, x in self.h.items()})

    def __sub__(self, o):
        if not isinstance(o, HDual):
            return HDual(self.v - o, self.g, self.h)
        return HDual(self.v - o.v, [a - b for a, b in zip(self.g, o.g)], {p: self.h[p] - o.h[p] for p in self.h})

    def __rsub__(self, o):
        return HDual(o - self.v, [-a for a in self.g], {p: -x for p, x in self.h.items()})

    # ---------- products and quotients ----------
    def __mul__(self, o):
        if not isinstance(o, HDual):
            return HDual(self.v * o, [a * o for a in self.g], {p: x * o for p, x in self.h.items()})
        a, b = self, o
        g = [ai * b.v + a.v * bi for ai, bi in zip(a.g, b.g)]
        h = {}
        for (i, j), aij in a.h.items():
            h[(i, j)] = aij * b.v + a.g[i] * b.g[j] + a.g[j] * b.g[i] + a.v * b.h[(i, j)]
        return HDual(a.v * b.v, g, h)

    __rmul__ = __mul__

    def __truediv__(self, o):
        if not isinstance(o, HDual):
            return HDual(self.v / o, [a / o for a in self.g], {p: x / o for p, x in self.h.items()})
        a, b = self, o
        q = a.v / b.v
        g = [(ai - q * bi) / b.v for ai, bi in zip(a.g, b.g)]
        h = {}
        for (i, j), aij in a.h.items():
            h[(i, j)] = (aij - g[i] * b.g[j] - g[j] * b.g[i] - q * b.h[(i, j)]) / b.v
        return HDual(q, g, h)

    def __rtruediv__(self, o):
        b = self
        q = o / b.v
        g = [-(q * bi) / b.v for bi in b.g]
        h = {}
        for (i, j), bij in b.h.items():
            h[(i, j)] = -(g[i] * b.g[j] + g[j] * b.g[i] + q * bij) / b.v
        return HDual(q, g, h)

    # ---------- roots and powers ----------
    def sqrt(self):
        s = self.v.sqrt()
        two_s = 2 * s
        g = [ai / two_s for ai in self.g]
        h = {(i, j): (aij - 2 * (g[i] * g[j])) / two_s for (i, j), aij in self.h.items()}
        return HDual(s, g, h)

    def cbrt(self):
        c = ivcbrt(self.v)
        three_c2 = 3 * (c * c)
        g = [ai / three_c2 for ai in self.g]
        h = {(i, j): (aij - 6 * (c * (g[i] * g[j]))) / three_c2 for (i, j), aij in self.h.items()}
        return HDual(c, g, h)

    def __pow__(self, k):
        assert isinstance(k, int) and k >= 0
        if k == 0:
            return HDual.const(IV.point(np.ones_like(self.v.lo)), self.K)
        out = self
        for _ in range(k - 1):
            out = out * self
        return out


def taylor2_parts(Rm, Rb):
    """from a point Dual Rm (value, gradient at the midpoint) and a box HDual Rb: absolute bounds
    (|f(m)|, |f_i(m)|, |H_ij(box)|) as numpy arrays"""
    return (Rm.v.absmax(), [x.absmax() for x in Rm.g], {p: x.absmax() for p, x in Rb.h.items()})
