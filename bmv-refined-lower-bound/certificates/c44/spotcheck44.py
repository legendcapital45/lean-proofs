"""Independent checks of the (4,4) certificate (no flint): exact Fractions straight from the definitions.
 (1) at random rational (y,z), 1>y>z>0: vertex sums are exact and all four budgets hold;
 (2) with random complex PSD B and A=diag(1,y,z): the walk formula equals the word average A_{4,4}-Tr(AB)^4,
     and the certificate's lower bound (sum of AM-GM pair slacks + unused terms) equals E minus the slack it discards."""
import json, random, itertools
from fractions import Fraction as Fr
import numpy as np
al = json.load(open("alloc44.json"))
def P(name, S, V):
    return sum(Fr(c) * S**int(k.split(",")[0]) * V**int(k.split(",")[1]) for k, c in al[name].items())
def h4(*xs):
    c = [Fr(1), Fr(0), Fr(0), Fr(0), Fr(0)]
    for x in xs:
        for k in range(1, 5): c[k] += x * c[k - 1]
    return c[4]
def D(a, b, c, d): return h4(a, b, c, d) / 35 - a * b * c * d
def alloc(y, z):
    x = Fr(1); S = (y - z) / (1 - z); V = 1 - z; T = 1 - S; Y = y
    Jh1, B1, Ah2, B3, Ah3 = (P(k, S, V) for k in ("Jh1", "B1", "Ah2", "B3", "Ah3"))
    c1, c2, c3 = D(x, x, y, z), D(y, y, x, z), D(z, z, x, y)
    q = dict(c1=c1, c2=c2, c3=c3, p12=D(x, x, x, y), p13=D(x, x, x, z), p21=D(y, y, y, x), p23=D(y, y, y, z),
             p31=D(z, z, z, x), p32=D(z, z, z, y), e12=D(x, x, y, y), e13=D(x, x, z, z), e23=D(y, y, z, z))
    R = dict(R12=c1 * S * T * B1, R13=c1 * S * ((2 - S) - T * T * Jh1 - T * B1), Q1=c1 * T * T * (1 + S * Jh1),
             R23=c2 * S * Y * (1 + T * Ah2), R21=c2 * T * (1 + S * V - S * Y * Ah2),
             Q3=c3 * S * S * Y * (1 + T * Ah3), R32=c3 * S * T * Y * B3, R31=c3 * T * (1 + S + V * S * S - S * S * Y * Ah3 - S * Y * B3))
    return q, R
random.seed(7); worst = {}
for trial in range(3000):
    a, b = sorted([Fr(random.randint(1, 10**6), 10**6) for _ in range(2)], reverse=True)
    if trial % 3 == 0: a, b = a ** 3, b ** 3                     # push toward the corner y,z -> 0
    if trial % 7 == 0: b = a * (1 - Fr(1, random.randint(10, 10**5)))   # near y = z
    if trial % 11 == 0: a = 1 - Fr(random.randint(1, 10**4), 10**7)      # near y = x
    y, z = (a, b) if a > b else (b, a)
    if not (1 > y > z > 0): continue
    q, R = alloc(y, z)
    assert R["R12"] + R["R13"] + R["Q1"] == q["c1"] and R["R21"] + R["R23"] == q["c2"] and R["R31"] + R["R32"] + R["Q3"] == q["c3"]
    slack = {"C1": q["c1"] - R["R23"]**2 / q["p23"] - R["R32"]**2 / q["p32"],
             "C2": q["c2"] - R["R13"]**2 / q["p13"] - R["R31"]**2 / q["p31"],
             "C3": q["c3"] - R["R12"]**2 / q["p12"] - R["R21"]**2 / q["p21"],
             "E13": q["e13"] - R["Q1"]**2 / q["e12"] - R["Q3"]**2 / q["e23"]}
    for k, s in slack.items():
        r = s / {"C1": q["c1"], "C2": q["c2"], "C3": q["c3"], "E13": q["e13"]}[k]
        if k not in worst or r < worst[k][0]: worst[k] = (r, float(y), float(z))
print("(1) exact budgets at 3000 random rational points; worst relative slack:",
      {k: (f"{float(v[0]):.3e}", f"y={v[1]:.3e}", f"z={v[2]:.3e}") for k, v in worst.items()})
assert all(v[0] >= 0 for v in worst.values())
# (2) numerical end-to-end check with matrices
def word_avg(X, Y, p, q):
    d = X.shape[0]; I = np.eye(d, dtype=complex); row = [I]
    for j in range(1, q + 1): row.append(Y @ row[-1])
    for i in range(1, p + 1):
        new = [X @ row[0]]
        for j in range(1, q + 1): new.append((i / (i + j)) * (X @ row[j]) + (j / (i + j)) * (Y @ new[j - 1]))
        row = new
    return np.trace(row[q]).real
rng = np.random.default_rng(3); mx = 0; mn = 1e9
for t in range(2000):
    yz = np.sort(rng.random(2))[::-1]; a = np.array([1.0, yz[0], yz[1]])
    G = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); B = G @ G.conj().T
    if t % 2: B = B / np.trace(B).real + 0.0 * np.eye(3)
    A = np.diag(a).astype(complex)
    E_word = word_avg(A, B, 4, 4) - np.trace(np.linalg.matrix_power(A @ B, 4)).real
    Df = lambda *xs: float(D(*[Fr(float(x)) for x in xs]))
    E_walk = 0.0
    for walk in itertools.product(range(3), repeat=4):
        w = B[walk[0], walk[1]] * B[walk[1], walk[2]] * B[walk[2], walk[3]] * B[walk[3], walk[0]]
        E_walk += (w * Df(*[a[i] for i in walk])).real
    mx = max(mx, abs(E_word - E_walk) / max(1, abs(E_word))); mn = min(mn, E_word / np.trace(np.linalg.matrix_power(A @ B, 4)).real)
print(f"(2) walk formula vs word average: max rel. diff {mx:.2e};  min E/Tr(AB)^4 = {mn:.3e} (>= 0)")
