"""Pointwise blown-up margins near the edge y = z: Gram over z~ = (W0, S*W1) at fixed (S,V)."""
import sys, numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
import strip as ST, sos_cert as SC
def margin(bases, Eco, S, V):
    Ev = {}
    for (p, q), d in Eco.items():
        f = float(S) ** p * float(V) ** q
        for g, v in d.items(): Ev[g] = Ev.get(g, 0.0) + float(v) * f
    scale = max(abs(v) for v in Ev.values())
    gset = set(Ev); prods = {}
    for k, (w0, w1) in bases.items():
        B = w0 + w1; n0 = len(w0)
        for i in range(len(B)):
            for j in range(i, len(B)):
                s = (1 if i < n0 else 0) + (1 if j < n0 else 0); pr = ST.poly_mul(B[i], B[j])
                prods[(k, i, j)] = (float(S) ** (2 - s), pr); gset |= set(pr)
    gidx = {g: r for r, g in enumerate(sorted(gset))}
    eps = cp.Variable(); cons = [eps <= 1]; expr = 0
    for k, (w0, w1) in bases.items():
        n = len(w0) + len(w1); G = cp.Variable((n, n), symmetric=True); cons.append(G - eps * np.eye(n) >> 0)
        rows, cols, vals = [], [], []
        for (kk, i, j), (fac, pr) in prods.items():
            if kk != k: continue
            for g, v in pr.items(): rows.append(gidx[g]); cols.append(i * n + j); vals.append(fac * float(v) * (1 if i == j else 2))
        expr = expr + sp.csr_matrix((vals, (rows, cols)), shape=(len(gidx), n * n)) @ cp.vec(G, order="C")
    b = np.zeros(len(gidx))
    for g, v in Ev.items(): b[gidx[g]] = v / scale
    pr = cp.Problem(cp.Maximize(eps), cons + [expr == b])
    try: pr.solve(solver=cp.CLARABEL); return pr.status, eps.value
    except Exception as ex: return "solver error", None
if __name__ == "__main__":
    model = SC.Model("real"); bases, Eco = ST.setup(model)
    V = Fr(sys.argv[1]) if len(sys.argv) > 1 else Fr(1, 4)
    for S in [Fr(1, 8), Fr(1, 32), Fr(1, 128), Fr(1, 512), Fr(0)]:
        st, m = margin(bases, Eco, S, V)
        print(f"V={V} S={float(S):.5f}: blown-up Gram {st}, margin {m}", flush=True)
