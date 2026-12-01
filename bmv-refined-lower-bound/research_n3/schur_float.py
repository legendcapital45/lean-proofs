"""Non-rigorous float estimate of sup_{w'} B(w') for the (n,3) kernel (design check before the rigorous run).
B(w') = int |Phi(w',u) - d(w') d(w' e^{-u}) k(u)| du,  k = (kappa + eps)/c_n,  eps = eta e^{-lam|u|}."""
import sys, numpy as np, sympy as sp
from scipy import integrate
import kernel_n as KN
n = int(sys.argv[1]); eta = float(sys.argv[2]); lam = float(sys.argv[3])
d = KN.build(n)
F2 = sp.lambdify((KN.A, KN.B, KN.C), d["F2"], "numpy", cse=True)
r1 = sp.lambdify((KN.A, KN.B), d["rho1"], "numpy", cse=True)
cr = np.cbrt
def F2abc(a, b, c): return F2(cr(a), cr(b), cr(c))            # b <= c
def rho1(a, x): return r1(cr(a), cr(x))
cn = float(r1(0.0, 1.0))
def kappa(u): u = np.abs(u); return np.exp((n - 4) * u / 2) * F2abc(0.0, np.exp(-u), 1.0)
def Phi(w, u):
    u = np.asarray(u, float); b = np.where(u >= 0, w + 1.0, w + np.exp(u)); c = np.where(u >= 0, w + np.exp(u), w + 1.0)
    x1, x2 = w + 1.0, w + np.exp(u)
    return F2abc(w, b, c) * np.exp(u / 2) / np.sqrt(rho1(w, x1) * rho1(w, x2))
K0 = kappa(np.array([0.0]))[0]
def dfun(v):
    v = np.asarray(v, float)
    return np.sqrt(F2abc(v, v + 1.0, v + 1.0) / ((v + 1.0) * rho1(v, v + 1.0)) * cn / K0)
us = np.linspace(-30, 30, 12001); du = us[1] - us[0]
kv = (kappa(us) + eta * np.exp(-lam * np.abs(us))) / cn
# check kappa_hat + eps_hat >= 0
uu = np.linspace(0, 40, 40001); kk = kappa(uu)
xis = np.linspace(0, 40, 801)
kh = np.array([2 * np.trapezoid(kk * np.cos(x * uu), uu) for x in xis]); eh = 2 * eta * lam / (lam**2 + xis**2)
print(f"n={n}: c_n={cn:.4f}, min(kappa_hat+eps_hat) on [0,40] = {np.min(kh + eh):+.4e} (min kappa_hat {kh.min():+.4e})", flush=True)
worst, warg = 0, None
for w in np.concatenate([[1e-12], np.geomspace(1e-10, 1e8, 300)]):
    with np.errstate(all="ignore"):
        dd = dfun(w * np.exp(-us))
        R = Phi(w, us) - dfun(np.array([w]))[0] * dd * kv
    B = np.nansum(np.abs(R)) * du
    if B > worst: worst, warg = B, w
print(f"n={n}: float estimate sup_w' B(w') = {worst:.4f} at w' = {warg:.3g}  (eps cost 2eta/(lam c_n) = {2*eta/(lam*cn):.4f})")
