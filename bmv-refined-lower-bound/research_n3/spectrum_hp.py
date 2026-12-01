"""High-precision a = 0 Fourier minimum and float a = 1 Nystrom minimum for the (n,3) kernels."""
import sys, numpy as np, sympy as sp, time
import kernel_n as KN
from mpmath import mp, mpf, cbrt, exp, quad, cos, inf
mp.dps = 120
for n in [int(x) for x in sys.argv[1:]]:
    t0 = time.time(); d = KN.build(n)
    F2m = sp.lambdify((KN.A, KN.B, KN.C), d["F2"], "mpmath", cse=True); r1m = sp.lambdify((KN.A, KN.B), d["rho1"], "mpmath", cse=True)
    cn = r1m(mpf(0), mpf(1))
    kap = lambda u: exp((n - 4) * u / 2) * F2m(mpf(0), exp(-u / 3), mpf(1))
    us = [mpf(i) / 100 for i in range(0, 3001)]          # u in [0, 30]
    kv = [kap(u) for u in us]
    g0p = (kap(mpf('1e-30')) - kap(mpf(0))) / mpf('1e-30')
    xis = np.linspace(0, 12, 241)
    def khat(x):
        s = mpf(0); h = mpf(1) / 100
        for i in range(len(us) - 1): s += (kv[i] * cos(x * us[i]) + kv[i + 1] * cos(x * us[i + 1])) * h / 2
        return 2 * s
    kh = [float(khat(mpf(x))) for x in xis]
    lm0 = min(kh) / float(cn)
    F2n = sp.lambdify((KN.A, KN.B, KN.C), d["F2"], "numpy", cse=True); r1n = sp.lambdify((KN.A, KN.B), d["rho1"], "numpy", cse=True)
    s = np.linspace(-10, 10, 600); x = np.exp(s); ds = s[1] - s[0]; Bc = np.cbrt(1 + x); Ac = np.ones_like(x)
    I, J = np.meshgrid(np.arange(len(s)), np.arange(len(s)), indexing="ij"); lo = np.minimum(I, J); hi = np.maximum(I, J)
    with np.errstate(all="ignore"):
        Fm = F2n(Ac[lo], Bc[lo], Bc[hi]); rr = r1n(Ac, Bc)
    Tm = Fm * np.exp((s[I] + s[J]) / 2) * ds / np.sqrt(np.outer(rr, rr))
    ev = np.linalg.eigvalsh((Tm + Tm.T) / 2)
    print(f"n={n}: kappa'(0) = {mp.nstr(g0p, 5)}; a=0: lambda_min(T0) = {lm0:+.4f} at xi = {xis[int(np.argmin(kh))]:.2f}; a=1: lambda_min = {ev[0]:+.4f}  ({time.time()-t0:.0f}s)", flush=True)
