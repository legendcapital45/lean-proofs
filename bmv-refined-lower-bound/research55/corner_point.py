"""Corner test: three-tier basis (W0, St*W1', St*y^{3/2}*W1b), W1b = l11-free part of the face, St = y - z."""
import sys, numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
import flint, strip as ST, sos_cert as SC, boxes, boxcert as BC, blowup_test as BT
model = SC.Model("real")
def tiers():
    W = boxes.W_polys(model)
    gen = BC.facial(model, boxes.E_of({c: SC.Dex([{0: Fr(1), 1: Fr(3, 5), 2: Fr(1, 2)}[i] for i in c]) for c in boxes.classes}, W), {})
    cls = lambda e: tuple(sum(e[v] for v in grp) % 2 for grp in model.groups)
    out = {}
    for k, (blk, basis) in gen.items():
        face = [{e: c for e, c in zip(blk, v) if c != 0} for v in basis]
        # l11-free subspace of the face: combinations whose l11-containing coefficients vanish
        mons_l11 = [e for e in blk if e[0] > 0]
        rows = [[f.get(e, Fr(0)) for f in face] for e in mons_l11]
        null = SC.nullspace_exact(rows) if rows else [[Fr(int(i == j)) for j in range(len(face))] for i in range(len(face))]
        w1b = []
        for v in null:
            p = {}
            for c, f in zip(v, face):
                if c:
                    for e, x in f.items(): p[e] = p.get(e, 0) + c * x
            p = {e: x for e, x in p.items() if x != 0}
            if p: w1b.append(p)
        w0 = [p for p in BT.W0 if cls(next(iter(p))) == k]
        # W1' = greedy complement of span(W0 + W1b) in the face
        def rank(vecs):
            if not vecs: return 0
            mons = sorted(set(e for v in vecs for e in v)); M = flint.fmpq_mat(len(vecs), len(mons))
            for i, v in enumerate(vecs):
                for j, e in enumerate(mons):
                    if e in v: M[i, j] = flint.fmpq(v[e].numerator, v[e].denominator)
            return M.rank()
        chosen = w0 + w1b; r = rank(chosen); w1 = []
        for f in face:
            if rank(chosen + [f]) > r: chosen.append(f); w1.append(f); r += 1
        out[k] = (w0, w1, w1b)
    return out
def margin(T, y, z):
    W = boxes.W_polys(model); a = {0: 1.0, 1: float(y), 2: float(z)}
    Ev = boxes.E_of({c: SC.Dex([{0: Fr(1), 1: Fr(y), 2: Fr(z)}[i] for i in c]) for c in boxes.classes}, W)
    Ev = {g: float(v) for g, v in Ev.items()}; scale = max(abs(v) for v in Ev.values())
    St = float(y) - float(z); f1, f2 = St, St * float(y) ** 1.5
    gset = set(Ev); prods = {}
    for k, (w0, w1, w1b) in T.items():
        B = [(p, 1.0) for p in w0] + [(p, f1) for p in w1] + [(p, f2) for p in w1b]
        for i in range(len(B)):
            for j in range(i, len(B)):
                pr = ST.poly_mul(B[i][0], B[j][0]); prods[(k, i, j)] = (B[i][1] * B[j][1], pr); gset |= set(pr)
    gidx = {g: r for r, g in enumerate(sorted(gset))}; eps = cp.Variable(); cons = [eps <= 1]; expr = 0
    for k, (w0, w1, w1b) in T.items():
        n = len(w0) + len(w1) + len(w1b); G = cp.Variable((n, n), symmetric=True); cons.append(G - eps * np.eye(n) >> 0)
        rows, cols, vals = [], [], []
        for (kk, i, j), (fac, pr) in prods.items():
            if kk == k:
                for g, v in pr.items(): rows.append(gidx[g]); cols.append(i * n + j); vals.append(fac * float(v) * (1 if i == j else 2))
        expr = expr + sp.csr_matrix((vals, (rows, cols)), shape=(len(gidx), n * n)) @ cp.vec(G, order="C")
    b = np.zeros(len(gidx))
    for g, v in Ev.items(): b[gidx[g]] = v / scale
    pr = cp.Problem(cp.Maximize(eps), cons + [expr == b])
    try: pr.solve(solver=cp.SCS, max_iters=50000, eps_abs=1e-10, eps_rel=1e-10); return float(eps.value)
    except Exception as ex: return None
if __name__ == "__main__":
    T = tiers(); print("tiers per block (W0, W1', W1b):", {k: (len(a), len(b), len(c)) for k, (a, b, c) in T.items()}, flush=True)
    for (y, z) in [(Fr(1, 8), 0), (Fr(1, 16), 0), (Fr(1, 32), 0), (Fr(1, 64), 0), (Fr(1, 16), Fr(1, 32)), (Fr(1, 32), Fr(1, 64)), (Fr(1, 64), Fr(1, 256))]:
        m = margin(T, y, Fr(z)); print(f"  (y,z)=({y},{z}): three-tier margin {m if m is None else format(m, '+.3e')}", flush=True)
