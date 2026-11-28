"""Independent checks of the E_{n,4} certificates (no FLINT): exact Fractions from the definitions.
(1) random rational X-points: vertex sums exact, four budgets >= 0;  (2) walk identity vs word average (numerical)."""
import json, random, itertools, sys
from fractions import Fraction as Fr
from math import comb
import numpy as np
sys.path.insert(0, "../../numerics")
from wordavg import word_avg
def run(n):
    al = json.load(open(f"alloc_n{n}.json")); k, e, m1, e3 = al["k"], al["e"], al["m1"], al["e3"]; N = comb(n + 3, 3); g = k * n // 4
    P = lambda name, S, V: sum(Fr(c) * S**int(key.split(",")[0]) * V**int(key.split(",")[1]) for key, c in al[name].items())
    def hn(xs):
        c = [Fr(1)] + [Fr(0)] * n
        for t in xs:
            for j in range(1, n + 1): c[j] += t * c[j - 1]
        return c[n]
    def D(*X): return hn([t**k for t in X]) / N - (X[0] * X[1] * X[2] * X[3])**g      # Delta_n at x = X^k
    random.seed(n); worst = {}
    for trial in range(1500):
        a, b = sorted([Fr(random.randint(1, 10**6), 10**6) for _ in range(2)], reverse=True)
        if trial % 3 == 0: a, b = a**3, b**3
        if trial % 7 == 0: b = a * (1 - Fr(1, random.randint(10, 10**5)))
        if trial % 11 == 0: a = 1 - Fr(random.randint(1, 10**4), 10**7)
        Y, Z = max(a, b), min(a, b)
        if not (1 > Y > Z > 0): continue
        X1 = Fr(1); S = (Y - Z) / (1 - Z); V = 1 - Z; T = 1 - S
        Ah2, B3, Ah3, It, Bh = (P(u, S, V) for u in ("Ah2", "B3", "Ah3", "It", "Bh"))
        It1 = P("It", Fr(1), V)
        c1, c2, c3 = D(X1, X1, Y, Z), D(Y, Y, X1, Z), D(Z, Z, X1, Y)
        p12, p13, p21, p23 = D(X1, X1, X1, Y), D(X1, X1, X1, Z), D(Y, Y, Y, X1), D(Y, Y, Y, Z)
        p31, p32, e12, e13, e23 = D(Z, Z, Z, X1), D(Z, Z, Z, Y), D(X1, X1, Y, Y), D(X1, X1, Z, Z), D(Y, Y, Z, Z)
        It13 = 1 + T * It; Bt1 = 1 + m1 * V - It1 + T * Bh
        R12 = c1 * S * T * Y**m1 * Bt1; R13 = c1 * S * Y**m1 * It13; Q1 = c1 - R12 - R13
        R23 = c2 * S * Y**e * (1 + T * Ah2); R21 = c2 - R23
        R32 = c3 * S * T * Y**e * B3; Q3 = c3 * S * S * Y**e3 * (1 + T * Ah3); R31 = c3 - R32 - Q3
        sl = {"C1": 1 - (R23**2 / p23 + R32**2 / p32) / c1, "C2": 1 - (R13**2 / p13 + R31**2 / p31) / c2,
              "C3": 1 - (R12**2 / p12 + R21**2 / p21) / c3, "E13": 1 - (Q1**2 / e12 + Q3**2 / e23) / e13}
        for kk, v in sl.items():
            if kk not in worst or v < worst[kk][0]: worst[kk] = (v, float(Y), float(Z))
    ok = all(v[0] >= 0 for v in worst.values())
    print(f"n={n}: exact budgets at random rational points: {'all >= 0' if ok else 'VIOLATION'}; worst relative slack:",
          {kk: f"{float(v[0]):.2e}" for kk, v in worst.items()})
    # (2) walk identity
    rng = np.random.default_rng(n); mx = 0
    for t in range(200):
        a = np.array([1.0, *sorted(rng.random(2), reverse=True)])
        G = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); B = G @ G.conj().T; A = np.diag(a).astype(complex)
        Ew = word_avg(A, B, n, 4) - np.trace(np.linalg.matrix_power(np.diag(a**(n / 4)) @ B, 4)).real
        def Df(xs):
            c = [1.0] + [0.0] * n
            for t_ in xs:
                for j in range(1, n + 1): c[j] += t_ * c[j - 1]
            return c[n] / N - np.prod(xs)**(n / 4)
        Ep = sum((B[w[0], w[1]] * B[w[1], w[2]] * B[w[2], w[3]] * B[w[3], w[0]] * Df([a[i] for i in w])).real for w in itertools.product(range(3), repeat=4))
        mx = max(mx, abs(Ew - Ep) / abs(Ew))
    print(f"      walk identity vs word average: max rel. diff {mx:.1e}")
    return ok
for n in [int(a) for a in sys.argv[1:]] or [5, 6, 7, 8]: run(n)
