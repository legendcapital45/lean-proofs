"""Truncated Taylor arithmetic (jets) over vectorised rigorous intervals (ivec.IV).
A Jet holds c[0..K] with c[k] an enclosure of f^{(k)}(x)/k!.  If the input variable is the jet (X_box, 1, 0, ...) and
every elementary function of it is given with box enclosures of its normalised derivatives, then after any sequence
of +, -, *, /, sqrt the coefficient c[k] encloses f^{(k)}(x)/k! for every x in the box (standard interval Taylor
arithmetic; each recurrence below is the exact Leibniz/Faa di Bruno recurrence evaluated in interval arithmetic)."""
import numpy as np
from ivec import IV


class Jet:
    __slots__ = ("c",)

    def __init__(self, c):
        self.c = list(c)

    @property
    def K(self):
        return len(self.c) - 1

    def _lift(self, o):
        if isinstance(o, Jet):
            return o
        z = IV.point(0.0)
        return Jet([o if isinstance(o, IV) else IV.const(o)] + [z] * self.K)

    def __add__(self, o):
        o = self._lift(o); return Jet([a + b for a, b in zip(self.c, o.c)])

    __radd__ = __add__

    def __neg__(self):
        return Jet([-a for a in self.c])

    def __sub__(self, o):
        o = self._lift(o); return Jet([a - b for a, b in zip(self.c, o.c)])

    def __rsub__(self, o):
        return self._lift(o) - self

    def __mul__(self, o):
        if not isinstance(o, Jet):
            o = o if isinstance(o, IV) else IV.const(o)
            return Jet([a * o for a in self.c])
        K = self.K
        out = []
        for k in range(K + 1):
            s = self.c[0] * o.c[k]
            for j in range(1, k + 1):
                s = s + self.c[j] * o.c[k - j]
            out.append(s)
        return Jet(out)

    __rmul__ = __mul__

    def __truediv__(self, o):
        if not isinstance(o, Jet):
            o = o if isinstance(o, IV) else IV.const(o)
            return Jet([a / o for a in self.c])
        K = self.K; q = []
        for k in range(K + 1):
            s = self.c[k]
            for j in range(k):
                s = s - q[j] * o.c[k - j]
            q.append(s / o.c[0])
        return Jet(q)

    def __rtruediv__(self, o):
        return self._lift(o) / self

    def sqrt(self):
        K = self.K; r = [self.c[0].sqrt()]
        two_r0 = r[0] * 2
        for k in range(1, K + 1):
            s = self.c[k]
            for j in range(1, k):
                s = s - r[j] * r[k - j]
            r.append(s / two_r0)
        return Jet(r)

    def __pow__(self, k):
        assert isinstance(k, int) and k >= 1
        out = self
        for _ in range(k - 1):
            out = out * self
        return out


def exp_jet(E, c, K):
    """jet of e^{c x} on a box, given the box enclosure E of e^{c x}: coefficients E c^k / k!"""
    from fractions import Fraction
    from math import factorial
    return Jet([E * IV.const(Fraction(c) ** k / factorial(k)) for k in range(K + 1)])
