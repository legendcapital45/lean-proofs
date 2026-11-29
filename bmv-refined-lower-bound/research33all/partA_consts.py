"""khat(0) = 2 int_0^inf g  (rigorous upper bound, Arb)."""
import flint
from flint import arb, acb
flint.ctx.prec = 80
def g_acb(z, analytic=False):
    r = (-z).exp(); t = 1 + 4 * r
    if analytic and t.real.lower() <= 0: return acb("nan")
    return (-z / 2).exp() * (acb(24) / 5) * r * r * (7 + 3 * r) * (-(acb(7) / 2) * t.log()).exp()
_I = acb.integral(lambda z, an: g_acb(z, an), 0, 60, rel_tol=arb(2)**-60).real + 48 * (arb(2)/5) * (-arb(150)).exp()
khat0_upper = float((2 * _I).upper())
