"""Spectrum of T = rho1^{-1/2} F2 rho1^{-1/2} for the (n,3) kernel.
 a = 0 (homogeneous, degree n-4 for F2, n-3 for rho1): T0 = convolution with kappa_n(u) = e^{(n-4)|u|/2} f_n(e^{-|u|}) / c_n,
   f_n(r) = F2(a=0; b=r, c=1),  c_n = rho1(a=0; b=1).  lambda_min(T0) = min_xi kappa_hat_n(xi)/c_n.
 a = 1: Nystrom in log coordinates on s in [-12, 12] (float64; spot-checked against mpmath)."""
import sys, numpy as np, sympy as sp, time
from scipy import integrate
import kernel_n as KN
from mpmath import mp, mpf, cbrt
mp.dps = 40
for n in [int(x) for x in sys.argv[1:]]:
    t0 = time.time(); d = KN.build(n)
    F2n = sp.lambdify((KN.A, KN.B, KN.C), d["F2"], "numpy", cse=True); r1n = sp.lambdify((KN.A, KN.B), d["rho1"], "numpy", cse=True)
    F2m = sp.lambdify((KN.A, KN.B, KN.C), d["F2"], "mpmath", cse=True); r1m = sp.lambdify((KN.A, KN.B), d["rho1"], "mpmath", cse=True)
    cn = float(r1m(mpf(0), mpf(1)))
    fn = lambda r: float(F2m(mpf(0), cbrt(mpf(r)), mpf(1)))
    kap = lambda u: np.exp((n - 4) * abs(u) / 2) * fn(np.exp(-abs(u)))
    us = np.linspace(0, 40, 4001); kv = np.array([kap(u) for u in us])
    xis = np.linspace(0, 15, 601)
    kh = np.array([2 * np.trapezoid(kv * np.cos(x * us), us) for x in xis])
    lm0 = kh.min() / cn
    # a = 1 Nystrom
    s = np.linspace(-12, 12, 700); x = np.exp(s); ds = s[1] - s[0]
    Bc = np.cbrt(1 + x); Ac = np.ones_like(x)
    I, J = np.meshgrid(np.arange(len(s)), np.arange(len(s)), indexing="ij"); lo = np.minimum(I, J); hi = np.maximum(I, J)
    with np.errstate(all="ignore"):
        Fm = F2n(Ac[lo], Bc[lo], Bc[hi]); rr = r1n(Ac, Bc)
    Tm = Fm * np.exp((s[I] + s[J]) / 2) * ds / np.sqrt(np.outer(rr, rr))
    ev = np.linalg.eigvalsh((Tm + Tm.T) / 2)
    # spot check float vs mpmath at a few points
    errs = [abs(float(F2m(mpf(1), cbrt(1 + mpf(p)), cbrt(1 + mpf(q)))) - F2n(1.0, np.cbrt(1 + p), np.cbrt(1 + q))) / abs(float(F2m(mpf(1), cbrt(1 + mpf(p)), cbrt(1 + mpf(q))))) for p, q in [(1e-5, 2e-5), (1e-3, 0.5), (0.3, 50.0), (100.0, 1e5)]]
    print(f"n={n}: c_n={cn:.4f}; a=0: lambda_min(T0) = {lm0:+.4f} (min kappa_hat at xi={xis[kh.argmin()]:.2f}); a=1: lambda_min = {ev[0]:+.4f}, lambda_max = {ev[-1]:+.3f}, min rho1 = {np.nanmin(rr):.3g}; float rel.err <= {max(errs):.1e}  ({time.time()-t0:.0f}s)", flush=True)
