"""Exact certificate for the refined BMV lower bound E_{4,4} (hence L_{4,4}) for 3x3 matrices.

Reduction (see README): with A = diag(x,y,z), x >= y >= z >= 0 (WLOG), Hagele's path expansion gives
    A_{4,4}(A,B) - Tr(AB)^4 = sum over closed 4-walks w(i) D(a_i),   D = h_4/35 - prod.
Grouping the walks and applying AM-GM to each negative triangle term reduces E_{4,4} >= 0 to four
resource inequalities C1, C2, C3, E13 in the two variables (S,V) of the unit square, for an explicit
polynomial allocation (Jh1, B1, Ah2, B3, Ah3) with rational coefficients.  This script checks all four
inequalities exactly (rational arithmetic, Bernstein coefficients with subdivision).
"""
import sys, time, pickle
from fractions import Fraction
from math import comb
import flint
from gmpy2 import mpq
from polys44 import F, S, V, ctx, one, exact_div

def rat(x, den=10**6):
    return Fraction(x).limit_denominator(den)

def load_alloc(path):
    if path.endswith(".json"):
        import json
        al = json.load(open(path)); out = {}
        for k in ("Jh1", "B1", "Ah2", "B3", "Ah3"):
            p = 0 * one
            for key, s in al[k].items():
                i, j = map(int, key.split(",")); q = Fraction(s)
                p = p + ctx.from_dict({(i, j): flint.fmpq(q.numerator, q.denominator)})
            out[k] = p
        return out
    d = pickle.load(open(path, "rb"))
    basis = d["basis"]; out = {}
    for k in ("Jh1", "B1", "Ah2", "B3", "Ah3"):
        p = 0 * one
        for (i, j), c in zip(basis, d[k]):
            q = rat(float(c))
            p = p + ctx.from_dict({(i, j): flint.fmpq(q.numerator, q.denominator)})
        out[k] = p
    return out

def build(al):
    Y = one - V + V * S; T = one - S
    Jh1, B1, Ah2, B3, Ah3 = (al[k] for k in ("Jh1", "B1", "Ah2", "B3", "Ah3"))
    A2 = 1 + T * Ah2
    I13 = (2 - S) - T * T * Jh1 - T * B1
    I31 = 1 + S + V * S * S - S * S * Y * Ah3 - S * Y * B3
    I21 = 1 + S * V - S * Y * Ah2
    J1 = 1 + S * Jh1; IQ3 = 1 + T * Ah3
    c1, c2, c3 = F["c1"], F["c2"], F["c3"]
    # sanity: vertex sums are identities (capacities add up to the needs)
    r12 = S * T * B1; r13 = S * I13; q1 = T * T * J1
    assert r12 + r13 + q1 == one
    r23 = S * Y * A2; r21 = T * I21
    assert r23 + r21 == one
    q3 = S * S * Y * IQ3; r32 = S * T * Y * B3; r31 = T * I31
    assert q3 + r32 + r31 == one
    G = {}
    # C1 :  c1 p23r p32r - c2^2 Y^2 A2^2 p32r - c3^2 T^2 Y^2 B3^2 p23r  >= 0   (vanishes on S = 1)
    G["C1"] = c1 * F["p23r"] * F["p32r"] - c2**2 * Y**2 * A2**2 * F["p32r"] - c3**2 * T**2 * Y**2 * B3**2 * F["p23r"]
    # C1 near the corner, using Y^2 <= (7/3) p23r and Y^2 <= 35 p32r:
    G["C1b"] = c1 - c2**2 * A2**2 * 7 / 3 - c3**2 * T**2 * B3**2 * 35
    # C2 :  c2 p13 p31 - c1^2 S^2 I13^2 p31 - c3^2 T^2 I31^2 p13 >= 0          (vanishes on S = 0, 1)
    G["C2"] = c2 * F["p13"] * F["p31"] - c1**2 * S**2 * I13**2 * F["p31"] - c3**2 * T**2 * I31**2 * F["p13"]
    # C3 :  c3 p12r p21r - c1^2 S^2 B1^2 p21r - c2^2 I21^2 p12r >= 0           (vanishes on S = 0)
    G["C3"] = c3 * F["p12r"] * F["p21r"] - c1**2 * S**2 * B1**2 * F["p21r"] - c2**2 * I21**2 * F["p12r"]
    # E13:  e13 e12r e23r - c1^2 T^2 J1^2 e23r - c3^2 S^2 Y^2 IQ3^2 e12r >= 0  (vanishes on S = 0, 1)
    G["E13"] = F["e13"] * F["e12r"] * F["e23r"] - c1**2 * T**2 * J1**2 * F["e23r"] - c3**2 * S**2 * Y**2 * IQ3**2 * F["e12r"]
    # E13 near the corner, using Y^2 <= 7 e23r:
    G["E13b"] = F["e13"] * F["e12r"] - c1**2 * T**2 * J1**2 - c3**2 * S**2 * IQ3**2 * F["e12r"] * 7
    return G

# ---------- Bernstein machinery (exact) ----------
def to_grid(p):
    dct = p.to_dict()
    du = max(int(i) for i, j in dct); dv = max(int(j) for i, j in dct)
    g = [[mpq(0)] * (dv + 1) for _ in range(du + 1)]
    for (i, j), c in dct.items():
        c = flint.fmpq(c)
        g[int(i)][int(j)] = mpq(int(c.p), int(c.q))
    return g

def taylor_shift(a, t0, h):
    b = list(a); m = len(b) - 1
    for kk in range(m):
        for i in range(m - 1, kk - 1, -1):
            b[i] += t0 * b[i + 1]
    hp = mpq(1); out = []
    for i in range(m + 1):
        out.append(b[i] * hp); hp *= h
    return out

BIN = {}
def to_bernstein(a):
    m = len(a) - 1
    if m not in BIN:
        BIN[m] = [[mpq(comb(kk, i), comb(m, i)) for i in range(kk + 1)] for kk in range(m + 1)]
    W = BIN[m]
    return [sum(W[kk][i] * a[i] for i in range(kk + 1)) for kk in range(m + 1)]

def bernstein_grid(g, u0, u1, v0, v1):
    du = len(g) - 1; dv = len(g[0]) - 1
    cols = [to_bernstein(taylor_shift([g[i][j] for i in range(du + 1)], u0, u1 - u0)) for j in range(dv + 1)]
    return [to_bernstein(taylor_shift([cols[j][i] for j in range(dv + 1)], v0, v1 - v0)) for i in range(du + 1)]

def certify(g, box, maxdepth, stats, depth=0):
    u0, u1, v0, v1 = box
    B = bernstein_grid(g, u0, u1, v0, v1)
    mn = min(min(r) for r in B)
    stats["boxes"] += 1
    if mn >= 0:
        stats["min_pos"] = min(stats["min_pos"], mn) if mn > 0 else stats["min_pos"]
        stats["zero_boxes"] += (mn == 0)
        return True
    corners = [B[0][0], B[0][-1], B[-1][0], B[-1][-1]]
    if min(corners) < 0:
        stats["fail"] = ("negative value at a box corner", [float(u) for u in box], [float(c) for c in corners]); return False
    if depth >= maxdepth:
        stats["fail"] = ("max depth", [float(u) for u in box], float(mn)); return False
    if (u1 - u0) >= (v1 - v0):
        um = (u0 + u1) / 2
        return certify(g, (u0, um, v0, v1), maxdepth, stats, depth + 1) and certify(g, (um, u1, v0, v1), maxdepth, stats, depth + 1)
    vm = (v0 + v1) / 2
    return certify(g, (u0, u1, v0, vm), maxdepth, stats, depth + 1) and certify(g, (u0, u1, vm, v1), maxdepth, stats, depth + 1)

def run(path, maxdepth=14):
    t0 = time.time()
    al = load_alloc(path)
    G = build(al)
    T = one - S
    H = {"C1": exact_div(G["C1"], T), "C1b": G["C1b"], "C2": exact_div(G["C2"], S * T), "C3": exact_div(G["C3"], S),
         "E13": exact_div(G["E13"], S * T), "E13b": exact_div(G["E13b"], S)}
    h = mpq(1, 2); z0 = mpq(0); o1 = mpq(1)
    jobs = [("C1  : G_C1/(1-S)        on [1/2,1]x[0,1]", "C1", (h, o1, z0, o1)),
            ("C1b : bounded C1        on [0,1/2]x[0,1]", "C1b", (z0, h, z0, o1)),
            ("C2  : G_C2/(S(1-S))     on [0,1]^2", "C2", (z0, o1, z0, o1)),
            ("C3  : G_C3/S            on [0,1]^2", "C3", (z0, o1, z0, o1)),
            ("E13 : G_E13/(S(1-S))    on [0,1]x[0,1/2]", "E13", (z0, o1, z0, h)),
            ("E13 : G_E13/(S(1-S))    on [1/2,1]x[1/2,1]", "E13", (h, o1, h, o1)),
            ("E13b: bounded E13 / S   on [0,1/2]x[1/2,1]", "E13b", (z0, h, h, o1))]
    ok_all = True
    for name, key, box in jobs:
        stats = {"boxes": 0, "min_pos": mpq(10**9), "zero_boxes": 0, "fail": None}
        ok = certify(to_grid(H[key]), box, maxdepth, stats)
        ok_all &= ok
        print(f"  {name}: {'OK' if ok else 'FAILED'}  deg={H[key].degrees()}  boxes={stats['boxes']}  "
              f"boxes touching a zero={stats['zero_boxes']}  min positive coeff~{float(stats['min_pos']):.3e}"
              + ("" if ok else f"  FAIL: {stats['fail']}") + f"  ({time.time()-t0:.1f}s)", flush=True)
    print("ALL FOUR RESOURCE INEQUALITIES CERTIFIED" if ok_all else "NOT CERTIFIED")
    return ok_all

if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "fit_deg2.pkl", int(sys.argv[2]) if len(sys.argv) > 2 else 14)
