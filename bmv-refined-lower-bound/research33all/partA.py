"""PART (A), rigorous (Arb ball arithmetic):  khat(xi) + epshat(xi) >= 0 for all real xi, where
   kappa(u) = g(|u|),  g(u) = e^{-u/2} f(e^{-u}),  f(r) = (24/5) r^2 (7+3r) (1+4r)^{-7/2},
   khat(xi) = 2 int_0^inf g(u) cos(xi u) du,   eps(u) = ETA e^{-LAM|u|},  epshat(xi) = 2 ETA LAM/(LAM^2+xi^2).
Steps:  (A1) Lipschitz constant L >= |d/dxi (khat+epshat)|, from 2 int u g(u) du (Arb integral) + |epshat'|_max;
        (A2) on a grid xi_j in [0, XI]: rigorous khat(xi_j) via acb.integral on [0,UA] + tail <= 2*48*(2/5)e^{-5UA/2};
             check khat+epshat >= L*h/2 at every grid point;
        (A3) xi >= XI:  |khat| <= 2(|g'''(0)| + int|g''''|)/xi^4  (g'(0)=0 exactly) <= epshat(xi)."""
import time, sympy as sp, flint
from flint import arb, acb
flint.ctx.prec = 80
ETA, LAM = arb(1) / 4, arb(30)            # eps(u) = (1/4) e^{-30|u|}
XI, UA = 10, 60
def g_acb(z, analytic=False):
    r = (-z).exp(); t = 1 + 4 * r
    if analytic and (t.real.lower() <= 0 if hasattr(t.real, "lower") else False): return acb("nan")
    return (-z / 2).exp() * (acb(24) / 5) * r * r * (7 + 3 * r) * (-(acb(7) / 2) * t.log()).exp()
def integral(fun, a, b): return acb.integral(lambda z, an: fun(z, an), a, b, rel_tol=arb(2)**-60)
t0 = time.time()
tail = 2 * 48 * (arb(2) / 5) * (-arb(5) * UA / 2).exp()            # >= 2 int_UA^inf |g|, since g(u) <= 48 e^{-5u/2}
Iug = integral(lambda z, an: z * g_acb(z, an), 0, UA).real + 48 * (arb(2)/5) * (UA + arb(2)/5) * (-arb(5)*UA/2).exp()
L = 2 * Iug.upper() + (3 * arb(3).sqrt() / 4) * ETA / LAM**2       # |khat'| <= 2 int u g ; |epshat'| <= (3 sqrt3/4) ETA/LAM^2
print(f"(A1) Lipschitz bound L = {L.upper()}  ({time.time()-t0:.1f}s)", flush=True)
h = arb(1) / 200; worst = None; n = 0
xi = arb(0)
while xi.lower() <= XI:
    kh = 2 * integral(lambda z, an: g_acb(z, an) * (xi * z).cos(), 0, UA).real
    val = kh - tail + 2 * ETA * LAM / (LAM**2 + xi**2)               # lower bound of khat + epshat at xi
    lowb = val.lower()
    if worst is None or lowb < worst[0]: worst = (lowb, xi.mid())
    if not (val - L * h / 2 > 0): print("FAIL at xi =", xi); break
    xi = xi + h; n += 1
print(f"(A2) grid of {n} points on [0,{XI}], spacing 1/200: min (khat+epshat) >= {worst[0]} at xi ~ {worst[1]}; all > L*h/2 = {(L*h/2).upper()}  ({time.time()-t0:.0f}s)", flush=True)
# (A3): derivatives of g, exact g'(0)=0, g'''(0); int |g''''| by rigorous upper Riemann sums on [0,40] + tail
u = sp.symbols("u", real=True); rr = sp.exp(-u)
gs = sp.exp(-u/2) * sp.Rational(24, 5) * rr**2 * (7 + 3*rr) / (1 + 4*rr)**sp.Rational(7, 2)
assert sp.simplify(sp.diff(gs, u).subs(u, 0)) == 0
g3 = sp.nsimplify(sp.simplify(sp.diff(gs, u, 3).subs(u, 0)))
g4 = sp.diff(gs, u, 4)
g4f = sp.lambdify(u, g4, modules=[{"exp": lambda x: x.exp(), "sqrt": lambda x: x.sqrt()}, "math"])
# write g4 = e^{-5u/2} * H(e^{-u}) symbolically to evaluate on balls without catastrophic wrapping: use r-form
r = sp.symbols("r", positive=True)
H4 = sp.simplify(g4.subs(u, -sp.log(r)) / r**sp.Rational(5, 2))       # g'''' = r^{5/2} H4(r), r = e^{-u}
H4f = sp.lambdify(r, H4, modules=[{"sqrt": lambda x: x.sqrt()}, "math"])
def bound_abs_int(a, b, nbox):
    s = arb(0); w = (arb(b) - a) / nbox
    for j in range(nbox):
        lo = arb(a) + j * w; box = lo.union(lo + w)
        rb = (-box).exp()
        val = rb ** (arb(5) / 2) * H4f(rb)
        s += w * abs(val).upper()
    return s
I4 = bound_abs_int(0, 40, 8000)
rt = arb(0).union((-arb(40)).exp())                                       # r in [0, e^{-40}] for the tail
tail4 = abs(H4f(rt)).upper() * (arb(2) / 5) * (-arb(100)).exp()            # int_40^inf |g''''| du = int_0^{e^-40} r^{3/2}|H4| dr
C4 = abs(arb(float(g3))) + arb(1e-15) + I4 + tail4
print(f"(A3) g'(0)=0, g'''(0)={g3} ;  int|g''''| <= {(I4 + tail4).upper()}", flush=True)
# need 2 ETA LAM/(LAM^2+xi^2) >= 2 C4/xi^4 for xi >= XI; the ratio xi^4/(LAM^2+xi^2) is increasing in xi
ok3 = (ETA * LAM * arb(XI)**4 - C4 * (LAM**2 + arb(XI)**2)) > 0
print(f"(A3) for xi >= {XI}: ETA*LAM*xi^4 >= C4*(LAM^2+xi^2): {ok3}", flush=True)
print("PART (A) VERIFIED" if ok3 else "PART (A) FAILED", f"({time.time()-t0:.0f}s)")
