"""Edge y = x (S = 1): explicit edge squares W0' (centre vertex 3) and blown-up margins with factor (1-S)."""
import sys, itertools as it, numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
import flint, boxes, sos_cert as SC, strip as ST, blowup_test as BT
model = SC.Model("real"); ctx = model.ctx; l11, l21, l22, l31, l32, l33 = ctx.gens(); z0 = 0 * l11
Mp = [[l11, z0, z0], [l21, l22, z0]]; r3 = [l31, l32, l33]
u = [sum(Mp[j][t] * r3[t] for t in range(3)) for j in range(2)]
Cp = [[sum(Mp[i][t] * Mp[j][t] for t in range(3)) for j in range(2)] for i in range(2)]
Mtu = [sum(Mp[j][t] * u[j] for j in range(2)) for t in range(3)]
Cu = [sum(Cp[i][j] * u[j] for j in range(2)) for i in range(2)]
MtCu = [sum(Mp[j][t] * Cu[j] for j in range(2)) for t in range(3)]
roots = [r3[a] * r3[b] * r3[c] * u[j] for a in range(3) for b in range(a, 3) for c in range(b, 3) for j in range(2)] \
      + [r3[a] * r3[b] * m for a in range(3) for b in range(a, 3) for m in Mtu] \
      + [r3[a] * u[i] * u[j] for a in range(3) for i in range(2) for j in range(i, 2)] \
      + [r3[a] * c for a in range(3) for c in Cu] + [m * u[j] for m in Mtu for j in range(2)] + list(MtCu)
W0p = [BT.todict(p) for p in roots if p != 0]
def check_formula(y, z):
    W = boxes.W_polys(model); a = {0: Fr(1), 1: Fr(y), 2: Fr(z)}
    E = boxes.E_of({c: SC.Dex([a[i] for i in c]) for c in boxes.classes}, W)
    q = lambda Mx, v: sum(v[i] * Mx[i][j] * v[j] for i in range(2) for j in range(2))
    C2 = [[sum(Cp[i][k] * Cp[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    C3 = [[sum(C2[i][k] * Cp[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    uu = u[0]**2 + u[1]**2; b3 = l31**2 + l32**2 + l33**2
    Dk = {k: SC.Dex([Fr(z)] * k + [Fr(1)] * (5 - k)) for k in range(1, 5)}; fq = lambda x: flint.fmpq(x.numerator, x.denominator)
    F = 5 * (fq(Dk[4]) * b3**3 * uu + fq(Dk[3]) * (b3**2 * q(Cp, u) + b3 * uu**2) + fq(Dk[2]) * (b3 * q(C2, u) + q(Cp, u) * uu) + fq(Dk[1]) * q(C3, u))
    Fd = BT.todict(F); keys = set(E) | set(Fd)
    return all(E.get(k, 0) == Fd.get(k, 0) for k in keys)
def setup1():
    bases, Eco = None, None
    saved = BT.W0; BT.W0 = W0p
    try: bases, Eco = ST.setup(model)
    finally: BT.W0 = saved
    return bases, Eco
def margin1(bases, Eco, S, V):
    T = 1 - S; Ev = {}
    for (p, q), d in Eco.items():
        f = float(S) ** p * float(V) ** q
        for g, v in d.items(): Ev[g] = Ev.get(g, 0.0) + float(v) * f
    scale = max(abs(v) for v in Ev.values()); gset = set(Ev); prods = {}
    for k, (w0, w1) in bases.items():
        B = w0 + w1; n0 = len(w0)
        for i in range(len(B)):
            for j in range(i, len(B)):
                s = (1 if i < n0 else 0) + (1 if j < n0 else 0); pr = ST.poly_mul(B[i], B[j]); prods[(k, i, j)] = (float(T) ** (2 - s), pr); gset |= set(pr)
    gidx = {g: r for r, g in enumerate(sorted(gset))}; eps = cp.Variable(); cons = [eps <= 1]; expr = 0
    for k, (w0, w1) in bases.items():
        n = len(w0) + len(w1); G = cp.Variable((n, n), symmetric=True); cons.append(G - eps * np.eye(n) >> 0)
        rows, cols, vals = [], [], []
        for (kk, i, j), (fac, pr) in prods.items():
            if kk == k:
                for g, v in pr.items(): rows.append(gidx[g]); cols.append(i * n + j); vals.append(fac * float(v) * (1 if i == j else 2))
        expr = expr + sp.csr_matrix((vals, (rows, cols)), shape=(len(gidx), n * n)) @ cp.vec(G, order="C")
    b = np.zeros(len(gidx))
    for g, v in Ev.items(): b[gidx[g]] = v / scale
    pr = cp.Problem(cp.Maximize(eps), cons + [expr == b])
    try: pr.solve(solver=cp.CLARABEL); return eps.value
    except Exception:
        try: pr.solve(solver=cp.SCS, max_iters=20000); return eps.value
        except Exception: return None
if __name__ == "__main__":
    print("edge formula at y = x = 1 (z = 1/3) holds exactly:", check_formula(1, Fr(1, 3)), flush=True)
    bases, Eco = setup1()
    print("blocks (dim W0', dim W1'):", {k: (len(a), len(b)) for k, (a, b) in bases.items()}, flush=True)
    for V in [Fr(1, 4), Fr(1, 2), Fr(3, 4)]:
        out = []
        for T in [Fr(1, 32), Fr(1, 256), Fr(0)]:
            m = margin1(bases, Eco, 1 - T, V); out.append(f"1-S={float(T):.4f}: {'fail' if m is None else format(float(m), '.4f')}")
        print(f"V={V}: " + "   ".join(out), flush=True)
