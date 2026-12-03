"""First-order automatic differentiation over vectorised rigorous intervals (ivec.IV).
A Dual holds an enclosure of a value v and enclosures of its partial derivatives g[0..K-1] with respect to K box
variables.  Evaluated on a box, (v, g) enclose (f, grad f) at every point of the box; evaluated at a point, v is a thin
enclosure of f.  Together they give the mean-value enclosure  f(box) in f(mid) + sum_k g_k(box) * (box_k - mid_k).
All elementary operations used here are rigorous: +,-,*,/ and sqrt are outward rounded (ivec); cube roots are
self-validated (y^3 checked against x in interval arithmetic); exponentials are never computed in floating point
(callers pass Arb-certified enclosures of e^{x} for the box variables)."""
import numpy as np
from ivec import IV

_dn = lambda x: np.nextafter(x, -np.inf)
_up = lambda x: np.nextafter(x, np.inf)


def ivcbrt(x):
    """rigorous cube root of an IV with x >= 0 (self-validating: widen until y_lo^3 <= x_lo and y_hi^3 >= x_hi)"""
    if np.any(x.lo < 0):
        raise ValueError("cbrt of negative interval")
    lo = np.cbrt(x.lo); hi = np.cbrt(x.hi)
    for _ in range(4):
        lo = _dn(lo); hi = _up(hi)
    # validate: (lo^3).hi <= x.lo  and  (hi^3).lo >= x.hi   (lo >= 0)
    lo = np.maximum(lo, 0.0)
    for _ in range(60):
        L = IV(lo) * IV(lo) * IV(lo); bad = L.hi > x.lo
        if not bad.any(): break
        lo = np.where(bad, _dn(lo * (1 - 1e-15)), lo); lo = np.maximum(lo, 0.0)
    else:
        raise ArithmeticError("cbrt validation failed (lo)")
    for _ in range(60):
        H = IV(hi) * IV(hi) * IV(hi); bad = H.lo < x.hi
        if not bad.any(): break
        hi = np.where(bad, _up(hi * (1 + 1e-15) + 5e-324), hi)
    else:
        raise ArithmeticError("cbrt validation failed (hi)")
    return IV(lo, hi)


def ivsqrt(x):
    return x.sqrt()


class Dual:
    __slots__ = ("v", "g")

    def __init__(self, v, g):
        self.v = v; self.g = g                       # v: IV, g: tuple of IV

    @staticmethod
    def const(c, K):
        c = c if isinstance(c, IV) else IV.const(c) if not isinstance(c, float) else IV.point(c)
        z = IV.point(0.0)
        return Dual(c, tuple(z for _ in range(K)))

    def __add__(self, o):
        if not isinstance(o, Dual):
            return Dual(self.v + o, self.g)
        return Dual(self.v + o.v, tuple(a + b for a, b in zip(self.g, o.g)))

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.v, tuple(-a for a in self.g))

    def __sub__(self, o):
        if not isinstance(o, Dual):
            return Dual(self.v - o, self.g)
        return Dual(self.v - o.v, tuple(a - b for a, b in zip(self.g, o.g)))

    def __rsub__(self, o):
        return Dual(o - self.v, tuple(-a for a in self.g))

    def __mul__(self, o):
        if not isinstance(o, Dual):
            return Dual(self.v * o, tuple(a * o for a in self.g))
        return Dual(self.v * o.v, tuple(a * o.v + self.v * b for a, b in zip(self.g, o.g)))

    __rmul__ = __mul__

    def __truediv__(self, o):
        if not isinstance(o, Dual):
            return Dual(self.v / o, tuple(a / o for a in self.g))
        q = self.v / o.v
        return Dual(q, tuple((a - q * b) / o.v for a, b in zip(self.g, o.g)))

    def __rtruediv__(self, o):
        q = o / self.v
        return Dual(q, tuple(-(q * a) / self.v for a in self.g))

    def sqrt(self):
        r = self.v.sqrt()
        return Dual(r, tuple(a / (2 * r) for a in self.g))

    def cbrt(self):
        r = ivcbrt(self.v)
        return Dual(r, tuple(a / (3 * r * r) for a in self.g))

    def __pow__(self, k):
        assert isinstance(k, int) and k >= 0
        if k == 0:
            return Dual(IV.point(np.ones_like(self.v.lo)), tuple(IV.point(0.0) for _ in self.g))
        out = self
        for _ in range(k - 1):
            out = out * self
        return out


def sqrt(x):
    return x.sqrt() if hasattr(x, "sqrt") else np.sqrt(x)        # IV, Dual, HDual


def cbrt(x):
    return x.cbrt() if hasattr(x, "cbrt") else ivcbrt(x)         # Dual, HDual; IV -> ivcbrt
