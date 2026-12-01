"""Which three-tier basis elements need larger scales as Y -> 0?  Pointwise SDP: minimise trace(G) subject to
G >= 0.004 I and the identity; record per-element diagonal entries at Y = 1/20 and 1/80 (t = 1/2) and report the
elements whose diagonal grows (fitted exponent of Y)."""
import numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
import corner_point as CP, strip as ST, sos_cert as SC, boxes
T = CP.tiers()
def solve(Y, t=Fr(1, 2)):
    y = Y * Y; z = (1 - t) * y
    W = boxes.W_polys(CP.model)
    Ev = boxes.E_of({c: SC.Dex([{0: Fr(1), 1: y, 2: z}[i] for i in c]) for c in boxes.classes}, W)
    Ev = {g: float(v) for g, v in Ev.items()}; scale = max(abs(v) for v in Ev.values())
    f1, f2 = float(t * y), float(t * y * Fr(Y)**3)
    gset = set(Ev); prods = {}; labels = {}
    for k, (w0, w1, w1b) in T.items():
        Bs = [(p, 1.0, 0, i) for i, p in enumerate(w0)] + [(p, f1, 1, i) for i, p in enumerate(w1)] + [(p, f2, 2, i) for i, p in enumerate(w1b)]
        labels[k] = [(b[2], b[3]) for b in Bs]
        for i in range(len(Bs)):
            for j in range(i, len(Bs)):
                pr = ST.poly_mul(Bs[i][0], Bs[j][0]); prods[(k, i, j)] = (Bs[i][1] * Bs[j][1], pr); gset |= set(pr)
    gidx = {g: r for r, g in enumerate(sorted(gset))}; cons = []; expr = 0; Gs = {}; obj = 0
    for k, (w0, w1, w1b) in T.items():
        n = len(w0) + len(w1) + len(w1b); G = cp.Variable((n, n), symmetric=True); Gs[k] = G
        cons.append(G - 0.004 * np.eye(n) >> 0); obj = obj + cp.trace(G)
        rows, cols, vals = [], [], []
        for (kk, i, j), (fac, pr) in prods.items():
            if kk == k:
                for g, v in pr.items(): rows.append(gidx[g]); cols.append(i * n + j); vals.append(fac * float(v) * (1 if i == j else 2))
        expr = expr + sp.csr_matrix((vals, (rows, cols)), shape=(len(gidx), n * n)) @ cp.vec(G, order="C")
    b = np.zeros(len(gidx))
    for g, v in Ev.items(): b[gidx[g]] = v / scale
    pr = cp.Problem(cp.Minimize(obj), cons + [expr == b]); pr.solve(solver=cp.SCS, max_iters=40000, eps_abs=1e-9, eps_rel=1e-9)
    return pr.status, {k: np.diag(G.value) for k, G in Gs.items()}, labels
st1, d1, lab = solve(Fr(1, 20)); st2, d2, _ = solve(Fr(1, 80))
print("status:", st1, st2)
for k in d1:
    for idx, (tier, i) in enumerate(lab[k]):
        a, b = d1[k][idx], d2[k][idx]
        if b > 0.05:
            ex = np.log(b / a) / np.log(4)          # growth per factor 4 decrease of Y: diag ~ Y^{-ex}
            print(f"block {k} tier {tier} elem {i}: diag {a:.3g} -> {b:.3g}  (~ Y^-{ex:.2f})")
