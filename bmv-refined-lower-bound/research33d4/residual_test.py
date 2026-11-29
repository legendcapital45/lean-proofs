"""Log-coordinates x = e^s.  T_w(s,t) = F2_w(e^s,e^t) e^{(s+t)/2} / sqrt(rho1_w(e^s) rho1_w(e^t)).
w = 0: T_0(s,t) = kappa(s-t)/c0, kappa(u) = e^{-|u|/2} f(e^{-|u|}), f(r) = (24/5) r^2 (7+3r)/(1+4r)^{7/2}, c0 = 17/(5*5^1.5).
(1) kappa_hat(xi) and its minimum (spectrum of T_0 = kappa_hat/c0).
(2) w = 1: P = d(s)d(t)(kappa + eps)(s-t)/c0 with d(s)^2 = T_1(s,s)/T_0(0), eps = eta e^{-lam|u|} (kappa_hat + eps_hat >= 0 => P PSD);
    Schur bound sup_s int |T_1 - P| dt  (need < 1)."""
import numpy as np
from scipy import integrate
c0 = 17 / (5 * 5**1.5)
def f(r): return 4.8 * r**2 * (7 + 3*r) / (1 + 4*r)**3.5
def kappa(u): u = np.abs(u); return np.exp(-u/2) * f(np.exp(-u))
def khat(xi): return 2 * integrate.quad(lambda u: kappa(u) * np.cos(xi * u), 0, 60, limit=400)[0]
xis = np.linspace(0, 30, 3001); kh = np.array([khat(x) for x in xis])
i = np.argmin(kh); print(f"kappa_hat(0) = {kh[0]:.5f} (= {kh[0]/c0:.4f} c0); min kappa_hat = {kh[i]:.6f} at xi = {xis[i]:.3f}  => lambda_min(T_0) = {kh[i]/c0:+.5f}")
neg = xis[kh < 0]; print(f"kappa_hat < 0 for xi in [{neg.min():.3f}, {neg.max():.3f}] (within the scanned range)")
def rho1(x, w): return (17*x**3 + 33*x**2*w + 21*x*w**2 + 3*w**3) / (5 * (x + w)**1.5 * (5*x + w)**1.5)
def F2(x, y, w):
    m, M = np.minimum(x, y), np.maximum(x, y)
    num = 42*M**2*m**2 + 15*M**2*m*w + M**2*w**2 + 18*M*m**3 + 78*M*m**2*w + 26*M*m*w**2 + 2*M*w**3 + 24*m**3*w + 34*m**2*w**2 + 11*m*w**3 + w**4
    return 4 * num / (5 * (M + w)**1.5 * (M + 4*m + w)**3.5)
s = np.linspace(-30, 30, 2401); ds = s[1] - s[0]; X = np.exp(s)
S, Tt = np.meshgrid(s, s, indexing="ij")
T1 = F2(np.exp(S), np.exp(Tt), 1.0) * np.exp((S + Tt) / 2) / np.sqrt(rho1(np.exp(S), 1.0) * rho1(np.exp(Tt), 1.0))
d = np.sqrt(np.diag(T1) / (kappa(0) / c0))
for eta, lam in [(0.0, 1.0), (0.004, 1.0), (0.006, 0.6), (0.01, 0.5)]:
    epsf = lambda u: eta * np.exp(-lam * np.abs(u))
    ok = all(khat(x) + 2 * eta * lam / (lam**2 + x**2) >= 0 for x in np.linspace(0, 40, 801))
    P = np.outer(d, d) * (kappa(S - Tt) + epsf(S - Tt)) / c0
    R = T1 - P
    schur = (np.abs(R).sum(axis=1) * ds).max()
    print(f"eta={eta}, lam={lam}: kappa_hat+eps_hat >= 0 on grid: {ok};  Schur bound sup_s int|T1-P|dt = {schur:.4f}")
