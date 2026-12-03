"""Probe for a sharper large-xi bound in PART (A_n): five integrations by parts instead of three.

   khat(xi) = 2 int_0^inf kappa(u) cos(xi u) du
            = -2 kappa'(0+)/xi^2 + 2 kappa'''(0+)/xi^4 + R5,   |R5| <= 2 I5 / xi^5,   I5 = int_0^inf |kappa^(5)|
   (C(g) = int g cos, S(h) = int h sin:  C(g) = -S(g')/xi,  S(h) = h(0+)/xi + C(h')/xi;  kappa^(k) -> 0 at infinity).
   With eps-hat = 2 ETA LAM/(LAM^2 + xi^2):
       xi^5 f(xi) >= psi(xi) := -2 kappa'(0) xi^3 + 2 kappa'''(0) xi - 2 I5 + 2 ETA LAM xi^5/(LAM^2 + xi^2),
   and psi > 0 on [XI5, inf) once psi(XI5) > 0 and -6 kappa'(0) XI5^2 + 2 kappa'''(0) >= 0 (then the cubic part is
   increasing there; the eps part is increasing anyway).  This prints XI5 next to the three-fold XI of partA_n.py.
   Same enclosures as partA_n.py (Jet cells of width 1/256 on [0, UC], mean-value form intersected with the direct
   enclosure, power-series tail beyond UC).
usage: python partA_ibp5_probe.py n"""
import sys, time, json, math, numpy as np, flint
from fractions import Fraction as Fr
from flint import arb
import rig
from ivec import IV
import partA_n as PA

n = int(sys.argv[1]); t0 = time.time()
cfg = json.load(open(f"weight_n{n}.json")); consts = json.load(open(f"consts_n{n}.json"))
ETA, LAM = Fr(cfg["eta"]).limit_denominator(1000), Fr(cfg["lam"]).limit_denominator(1000)
flint.ctx.prec = 200
eta, lam = arb(ETA.numerator) / ETA.denominator, arb(LAM.numerator) / LAM.denominator
M = rig.rmodel(n)
c0 = PA.kappa_iv(M, n, np.array([0.0]), np.array([0.0]), K=3)
kp0, k30 = c0[1], c0[3] * 6                       # kappa'(0+), kappa'''(0+) = 3! * c3
print(f"n = {n}: kappa'(0+) in [{kp0.lo[0]:.6f}, {kp0.hi[0]:.6f}],  kappa'''(0+) in [{k30.lo[0]:.4f}, {k30.hi[0]:.4f}]", flush=True)
UC = 60 if n >= 5 else 14
NCELL = UC * 256
U0 = np.arange(NCELL) / 256.0; U1 = (np.arange(NCELL) + 1) / 256.0
cK = PA.kappa_iv(M, n, U0, U1, K=6)
cM = PA.kappa_iv(M, n, (U0 + U1) / 2, (U0 + U1) / 2, K=5)
hw = IV(np.full(NCELL, -1 / 512.0), np.full(NCELL, 1 / 512.0))
def cell_int(k):           # int over [0, UC] of |kappa^(k)|, mean-value form of c_k = kappa^(k)/k!
    ck = cM[k] + cK[k + 1] * hw * (k + 1)
    ck = IV(np.maximum(ck.lo, cK[k].lo), np.minimum(ck.hi, cK[k].hi))
    return float(np.sum(math.factorial(k) * ck.absmax()) / 256.0) * (1 + 1e-9)
def cell_int2(k):          # second-order Taylor form: c_k(u) = c_k(m) + (k+1) c_{k+1}(m)(u-m) + C(k+2,2) c_{k+2}(cell)(u-m)^2
    h = 1 / 512.0
    b = (cM[k].absmax() + (k + 1) * cM[k + 1].absmax() * h + math.comb(k + 2, 2) * cK[k + 2].absmax() * h * h)
    b = np.minimum(b, cK[k].absmax())
    return float(np.sum(math.factorial(k) * b) / 256.0) * (1 + 1e-9)
print(f"   int|kappa'''|: first-order cells {cell_int(3):.6g}, second-order cells {cell_int2(3):.6g}", flush=True)
r = Fr(1, 2); Cb = math.comb(n + 2, 2)
S_ = sum((k + 1) * r ** (3 * k) for k in range(n + 1))
Mr = arb(Fr(S_, Cb).numerator) / Fr(S_, Cb).denominator * 2 + 2 * (arb(1) / 2) ** (2 * n)
def cij(i, j):
    kk = 3 * n - i - j; return Fr(kk * (kk - 3), 9) * Fr(j * (j - 3), 9)
def tail(k):               # int_UC^inf |kappa^(k)| <= sum_j |q_0j| |lam_j|^(k-1) e^{lam_j UC}, as in partA_n.py (k = 3)
    t = arb(0)
    for j in range(2 * n, 400):
        lamj = arb(n - 4) / 2 - arb(j - 6) / 3
        cj = cij(0, j)
        t += Mr * arb(2) ** j * (arb(abs(cj.numerator)) / cj.denominator) * abs(lamj) ** (k - 1) * (lamj * UC).exp()
    return t * 2
I3_first = arb(cell_int(3)) + tail(3)
I3 = arb(cell_int2(3)) + tail(3)
I5 = arb(cell_int(5)) + tail(5)
print(f"   I3 first-order {float(I3_first.upper()):.6g}  ->  second-order {float(I3.upper()):.6g}", flush=True)
print(f"   I3 = int|kappa'''| <= {float(I3.upper()):.6g},   I5 = int|kappa^(5)| <= {float(I5.upper()):.6g}   ({time.time()-t0:.0f}s)", flush=True)
kp0a, k3lo = arb(float(kp0.hi[0])), arb(float(k30.lo[0]))
assert kp0.hi[0] < 0
phi3 = lambda x: -2 * kp0a * x + 2 * eta * lam * x ** 3 / (lam ** 2 + x ** 2)
XI3 = Fr(1, 2)
while not (phi3(arb(XI3.numerator) / XI3.denominator) - 2 * I3 > 0): XI3 += Fr(1, 2)
psi = lambda x: -2 * kp0a * x ** 3 + 2 * k3lo * x - 2 * I5 + 2 * eta * lam * x ** 5 / (lam ** 2 + x ** 2)
XI5 = Fr(1, 2)
while not (psi(arb(XI5.numerator) / XI5.denominator) > 0 and (-6 * kp0a * (arb(XI5.numerator) / XI5.denominator) ** 2 + 2 * k3lo) > 0):
    XI5 += Fr(1, 2)
print(f"   three-fold bound: f > 0 for xi >= {float(XI3)};   five-fold bound: f > 0 for xi >= {float(XI5)}", flush=True)
json.dump(dict(n=n, kappa_p0_upper=float(kp0.hi[0]), kappa_ppp0_lower=float(k30.lo[0]), I3_upper=float(I3.upper()),
               I5_upper=float(I5.upper()), XI3=float(XI3), XI5=float(XI5)), open(f"partA_ibp5_n{n}.json", "w"), indent=1)
