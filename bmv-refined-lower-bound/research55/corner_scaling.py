"""Diagnose the corner chart near Y = 0: pointwise three-tier SDP (real B) at (y, z) = (Y^2, (1-t) Y^2), t = 1/2;
report the margin and the spectral norms of the optimal Gram blocks per tier (00, 01, 11, 02, 12, 22)."""
import numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
import corner_point as CP, strip as ST, sos_cert as SC, boxes
T = CP.tiers()
def solve(Y, t=0.5):
    y = Y * Y; z = (1 - t) * y
    W = boxes.W_polys(CP.model)
    Ev = boxes.E_of({c: SC.Dex([{0: Fr(1), 1: Fr(y).limit_denominator(10**12), 2: Fr(z).limit_denominator(10**12)}[i] for i in c]) for c in boxes.classes}, W)
    Ev = {g: float(v) for g, v in Ev.items()}; scale = max(abs(v) for v in Ev.values())
    f1, f2 = t * y, t * y * y**0.5
    gset = set(Ev); prods = {}
    for k, (w0, w1, w1b) in T.items():
        Bs = [(p, 1.0) for p in w0] + [(p, f1) for p in w1] + [(p, f2) for p in w1b]
        for i in range(len(Bs)):
            for j in range(i, len(Bs)):
                pr = ST.poly_mul(Bs[i][0], Bs[j][0]); prods[(k, i, j)] = (Bs[i][1] * Bs[j][1], pr); gset |= set(pr)
    gidx = {g: r for r, g in enumerate(sorted(gset))}; eps = cp.Variable(); cons = [eps <= 1]; expr = 0; Gs = {}
    for k, (w0, w1, w1b) in T.items():
        n = len(w0) + len(w1) + len(w1b); G = cp.Variable((n, n), symmetric=True); Gs[k] = (G, len(w0), len(w1)); cons.append(G - eps * np.eye(n) >> 0)
        rows, cols, vals = [], [], []
        for (kk, i, j), (fac, pr) in prods.items():
            if kk == k:
                for g, v in pr.items(): rows.append(gidx[g]); cols.append(i * n + j); vals.append(fac * float(v) * (1 if i == j else 2))
        expr = expr + sp.csr_matrix((vals, (rows, cols)), shape=(len(gidx), n * n)) @ cp.vec(G, order="C")
    b = np.zeros(len(gidx))
    for g, v in Ev.items(): b[gidx[g]] = v / scale
    pr = cp.Problem(cp.Maximize(eps), cons + [expr == b]); pr.solve(solver=cp.SCS, max_iters=30000, eps_abs=1e-9, eps_rel=1e-9)
    norms = {}
    for k, (G, n0, n1) in Gs.items():
        M = G.value; idx = {0: slice(0, n0), 1: slice(n0, n0 + n1), 2: slice(n0 + n1, M.shape[0])}
        for (p, q) in [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)]:
            blk = M[idx[p], idx[q]]
            if blk.size: norms[(p, q)] = max(norms.get((p, q), 0), np.linalg.norm(blk, 2))
    return eps.value, norms
for Y in (0.4, 0.2, 0.1, 0.05, 0.025):
    e, nr = solve(Y)
    print(f"Y={Y}: margin {e:.3e}; block norms " + ", ".join(f"{k}:{v:.3g}" for k, v in sorted(nr.items())), flush=True)
