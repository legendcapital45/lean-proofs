"""Design numerics for the all-dimension proof.  (A) kappa_hat + eps_hat >= 0;  (B) B(w') = int |Phi(w',u) - d(w') d(w' e^{-u}) k(u)| du < 1.
Phi(w',u) = T_{w'}(0,u) = F2_{w'}(min(1,e^u), max(1,e^u)) e^{u/2} / sqrt(rho1_{w'}(1) rho1_{w'}(e^u)).
k = (kappa + eps)/c0, eps(u) = eta e^{-lam|u|},  d(v)^2 = Phi(v,0) c0/kappa(0)."""
import numpy as np
from scipy import integrate
c0 = 17 / (5 * 5**1.5)
def f(r): return 4.8 * r**2 * (7 + 3*r) / (1 + 4*r)**3.5
def kappa(u): u = np.abs(u); return np.exp(-u/2) * f(np.exp(-u))
def khat(xi): return 2 * integrate.quad(lambda u: kappa(u) * np.cos(xi * u), 0, 50, limit=500)[0]
xis = np.concatenate([np.linspace(0, 20, 2001), np.linspace(20, 200, 1801)])
kh = np.array([khat(x) for x in xis])
neg = np.maximum(-kh, 0)
best = None
for lam in [2, 4, 6, 8, 10, 15, 20, 30]:
    # need 2 eta lam/(lam^2+xi^2) >= neg(xi)  ->  eta >= neg (lam^2+xi^2)/(2 lam)
    eta = np.max(neg * (lam**2 + xis**2) / (2 * lam)) * 1.15
    cost = 2 * eta / lam / c0
    print(f"lam={lam:5.1f}: eta={eta:.5f}, Schur cost of eps (w=0) = {cost:.4f}")
    if best is None or cost < best[2]: best = (lam, eta, cost)
lam, eta, _ = best; print("chosen lam, eta:", lam, eta)
print("tail check: xi^4 * kappa_hat at large xi:", [f"{x:.0f}:{x**4*khat(x):+.4f}" for x in (50, 100, 150, 200)])
def rho1(x, w): return (17*x**3 + 33*x**2*w + 21*x*w**2 + 3*w**3) / (5 * (x + w)**1.5 * (5*x + w)**1.5)
def F2(x, y, w):
    m, M = np.minimum(x, y), np.maximum(x, y)
    num = 42*M**2*m**2 + 15*M**2*m*w + M**2*w**2 + 18*M*m**3 + 78*M*m**2*w + 26*M*m*w**2 + 2*M*w**3 + 24*m**3*w + 34*m**2*w**2 + 11*m*w**3 + w**4
    return 4 * num / (5 * (M + w)**1.5 * (M + 4*m + w)**3.5)
def Phi(w, u): y = np.exp(u); return F2(1.0, y, w) * np.exp(u/2) / np.sqrt(rho1(1.0, w) * rho1(y, w))
def dt(v): return np.sqrt(Phi(v, 0.0) * c0 / kappa(0.0))
def k(u): return (kappa(u) + eta * np.exp(-lam * np.abs(u))) / c0
us = np.linspace(-60, 60, 24001); du = us[1] - us[0]
worst = 0; warg = None
for wp in np.concatenate([[0.0], np.geomspace(1e-12, 1e8, 401)]):
    R = Phi(wp, us) - dt(wp) * dt(wp * np.exp(-us)) * k(us)
    Bv = np.abs(R).sum() * du
    if Bv > worst: worst, warg = Bv, wp
print(f"max_w' B(w') = {worst:.4f} at w' = {warg:.3g}   (need < 1)")
