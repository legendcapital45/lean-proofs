"""Vectorised rigorous interval arithmetic on numpy float64 arrays.
Every operation computes with round-to-nearest and then widens each endpoint by one ulp (np.nextafter), which
gives a valid enclosure of the exact result.  Exact rational constants are converted with outward rounding.
Supported: +, -, *, / (divisor intervals must not contain 0), sqrt (argument >= 0), integer powers,
polynomial evaluation (Horner), hull, abs-upper bound."""
from fractions import Fraction
import numpy as np

_dn = lambda x: np.nextafter(x, -np.inf)
_up = lambda x: np.nextafter(x, np.inf)


class IV:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        lo = np.asarray(lo, dtype=float)
        hi = lo if hi is None else np.asarray(hi, dtype=float)
        self.lo, self.hi = lo, hi

    @staticmethod
    def const(q):
        """outward-rounded enclosure of an exact rational (Fraction / int / sympy Rational)"""
        q = Fraction(int(q.p), int(q.q)) if hasattr(q, "p") and hasattr(q, "q") else Fraction(q)
        f = q.numerator / q.denominator
        return IV(_dn(np.float64(f)), _up(np.float64(f)))

    @staticmethod
    def point(x):
        x = np.asarray(x, dtype=float)
        return IV(x, x)

    def __add__(self, o):
        if _foreign(o): return NotImplemented
        o = _iv(o)
        return IV(_dn(self.lo + o.lo), _up(self.hi + o.hi))

    __radd__ = __add__

    def __neg__(self):
        return IV(-self.hi, -self.lo)

    def __sub__(self, o):
        if _foreign(o): return NotImplemented
        o = _iv(o)
        return IV(_dn(self.lo - o.hi), _up(self.hi - o.lo))

    def __rsub__(self, o):
        if _foreign(o): return NotImplemented
        return _iv(o) - self

    def __mul__(self, o):
        if _foreign(o): return NotImplemented
        o = _iv(o)
        p = np.stack([self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi])
        return IV(_dn(p.min(axis=0)), _up(p.max(axis=0)))

    __rmul__ = __mul__

    def __truediv__(self, o):
        if _foreign(o): return NotImplemented
        o = _iv(o)
        if np.any((o.lo <= 0) & (o.hi >= 0)):
            raise ZeroDivisionError("divisor interval contains 0")
        p = np.stack([self.lo / o.lo, self.lo / o.hi, self.hi / o.lo, self.hi / o.hi])
        return IV(_dn(p.min(axis=0)), _up(p.max(axis=0)))

    def __rtruediv__(self, o):
        if _foreign(o): return NotImplemented
        return _iv(o) / self

    def sqrt(self):
        if np.any(self.lo < 0):
            raise ValueError("sqrt of an interval with negative part")
        return IV(_dn(np.sqrt(self.lo)), _up(np.sqrt(self.hi)))

    def __pow__(self, k):
        assert isinstance(k, int) and k >= 0
        out = IV.point(np.ones_like(self.lo))
        for _ in range(k):
            out = out * self
        if k % 2 == 0 and k > 0:  # even powers are >= 0
            out = IV(np.maximum(out.lo, 0.0), out.hi)
        return out

    def exp(self):
        return IV(_dn(_dn(np.exp(self.lo))), _up(_up(np.exp(self.hi))))   # np.exp is faithfully rounded; widen 2 ulp

    def absmax(self):
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    def hull(self, o):
        return IV(np.minimum(self.lo, o.lo), np.maximum(self.hi, o.hi))


def _foreign(o):
    """operands of other numeric classes (e.g. dualiv.Dual) handle mixed arithmetic themselves"""
    return type(o).__name__ in ("Dual", "Jet", "HDual")


def _iv(o):
    if isinstance(o, IV):
        return o
    if isinstance(o, (int, Fraction)) or hasattr(o, "q"):
        return IV.const(o)
    return IV.point(o)  # plain floats are treated as exact (only used for values that are exact in binary)


def horner(coeffs, x):
    """p(x) = sum coeffs[k] x^k with exact rational coefficients (list, low -> high), x an IV"""
    out = IV.const(coeffs[-1]) * IV.point(np.ones_like(x.lo))
    for c in reversed(coeffs[:-1]):
        out = out * x + IV.const(c)
    return out
