"""Triangle inequality for theta = arccos(rho) via concavity in log coordinates (tau = log beta).
For x<y<z: g(y) = th(x,y) + th(y,z) - th(x,z) vanishes at y = x and y = z; g >= 0 if g is concave in tau_y,
which holds if d^2/dtau2^2 th(tau1,tau2) <= 0 and d^2/dtau1^2 th(tau1,tau2) <= 0 for tau1 < tau2.
Also test the triangle inequality itself on random triples."""
import numpy as np
from mpmath import mp, mpf, sqrt as msqrt, acos, log as mlog, exp as mexp, diff
mp.dps = 30
def Q(w, b, g):
    R = msqrt((w + g) * (w + g + 4 * b)); return w + b + 3 * g + 4 * g * (g - b) / (w + g + 2 * b + R)
def rho(w, b, g):
    if b > g: b, g = g, b
    return (b / g) * Q(w, b, g) / msqrt((w + 4 * b) * (w + 4 * g))
def th(w, t1, t2): return acos(rho(w, mexp(t1), mexp(t2)))
worst1 = worst2 = -mp.inf
for w in (mpf(0), mpf(1)):
    for t1 in np.linspace(-8, 8, 33):
        for dlt in np.geomspace(1e-2, 16, 25):
            t1m, t2m = mpf(t1), mpf(t1) + mpf(dlt)
            d22 = diff(lambda x: th(w, t1m, x), t2m, 2)
            d11 = diff(lambda x: th(w, x, t2m), t1m, 2)
            worst1 = max(worst1, d22); worst2 = max(worst2, d11)
print("max d^2 theta/dtau2^2 (want <= 0):", mp.nstr(worst1, 5))
print("max d^2 theta/dtau1^2 (want <= 0):", mp.nstr(worst2, 5))
rng = np.random.default_rng(5); worst = mp.inf; arg = None
for t in range(20000):
    w = mpf(float(rng.choice([0.0, 1.0, rng.uniform(0, 20)])))
    x, y, z = sorted(rng.uniform(-9, 9, 3))
    val = th(w, mpf(x), mpf(y)) + th(w, mpf(y), mpf(z)) - th(w, mpf(x), mpf(z))
    if val < worst: worst, arg = val, (float(w), x, y, z)
print("triangle inequality: min of th12 + th23 - th13 over 20000 random triples:", mp.nstr(worst, 5), "at", arg)
