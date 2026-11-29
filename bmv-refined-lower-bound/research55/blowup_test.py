"""Blow-up test at the edge y = z (real B).  W0 = explicit edge squares l11*g (from the excursion formula),
W1 = complement of W0 inside the generic face.  Basis {W0, S*W1}; maximise the min eigenvalue of the
rescaled Gram G~.  If eps(S) stays bounded below as S -> 0, the edge strip admits a uniform certificate."""
import sys, itertools as it, numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
import flint, boxes, sos_cert as SC, boxcert as BC
model = SC.Model("real"); ctx = model.ctx; l11, l21, l22, l31, l32, l33 = ctx.gens()
w = [l21, l31]; M = [[l21, l22, 0 * l11], [l31, l32, l33]]                    # rows 2,3 of L
C = [[sum(M[i][t] * M[j][t] for t in range(3)) for j in range(2)] for i in range(2)]
Mtw = [sum(M[i][t] * w[i] for i in range(2)) for t in range(3)]
Cw = [sum(C[i][j] * w[j] for j in range(2)) for i in range(2)]
MtCw = [sum(M[i][t] * Cw[i] for i in range(2)) for t in range(3)]
G0 = [l11**3 * wi for wi in w] + [l11**2 * m for m in Mtw] + [l11**2 * w[i] * w[j] for i in range(2) for j in range(i, 2)] \
     + [l11 * c for c in Cw] + [l11 * m * wi for m in Mtw for wi in w] + list(MtCw)
W0 = [l11 * g for g in G0]
def todict(p): return {tuple(int(x) for x in k): Fr(int(flint.fmpq(v).p), int(flint.fmpq(v).q)) for k, v in p.to_dict().items()}
W0 = [todict(p) for p in W0 if p != 0]
def run(S, V=Fr(1, 2)):
    W = boxes.W_polys(model); y, z = 1 - V + V * S, 1 - V
    d = {c: SC.Dex([{0: Fr(1), 1: y, 2: z}[i] for i in c]) for c in boxes.classes}
    coef = boxes.E_of(d, W)
    # generic face (computed at a generic interior point so it does not shrink at S = 0)
    gen = BC.facial(model, boxes.E_of({c: SC.Dex([{0: Fr(1), 1: Fr(3, 5), 2: Fr(1, 2)}[i] for i in c]) for c in boxes.classes}, W), {})
    cls = lambda e: tuple(sum(e[v] for v in grp) % 2 for grp in model.groups)
    keys = list(gen); deg = sorted(set(tuple(a + b for a, b in zip(p, q)) for k in keys for p in gen[k][0] for q in gen[k][0]) | set(coef))
    gidx = {g: r for r, g in enumerate(deg)}; scale = float(max(abs(v) for v in coef.values()))
    eps = cp.Variable(); cons = [eps <= 1]; lhs = 0; info = []
    for k in keys:
        blk, basis = gen[k]; idx = {e: i for i, e in enumerate(blk)}
        Nf = np.array([[float(x) for x in v] for v in basis])                 # face basis rows (r x kk)
        w0 = [p for p in W0 if cls(next(iter(p))) == k]
        A0 = np.array([[float(p.get(e, 0)) for e in blk] for p in w0]) if w0 else np.zeros((0, len(blk)))
        if w0:   # W0 must lie in the face span
            res = np.linalg.lstsq(Nf.T, A0.T, rcond=None)[1]
            assert res.size == 0 or res.max() < 1e-9 * max(1, (A0**2).sum()), "W0 not in face"
        # complement of span(A0) inside span(Nf)
        Qf, _ = np.linalg.qr(Nf.T); P0 = Qf.T @ A0.T if w0 else np.zeros((Qf.shape[1], 0))
        if w0:
            U, s_, Vt = np.linalg.svd(P0, full_matrices=True); rank = int((s_ > 1e-9 * s_.max()).sum()); comp = U[:, rank:]
        else: rank = 0; comp = np.eye(Qf.shape[1])
        A1 = (Qf @ comp).T
        A0r = (Qf @ (U[:, :rank] if w0 else np.zeros((Qf.shape[1], 0)))).T
        Bm = np.vstack([A0r, float(S) * A1])                                   # basis: W0 (orthonormalised), S*W1
        r = Bm.shape[0]; info.append((k, A0r.shape[0], A1.shape[0]))
        G = cp.Variable((r, r), symmetric=True); cons.append(G - eps * np.eye(r) >> 0)
        kk = len(blk); rows, cols = zip(*[(gidx[tuple(a + b for a, b in zip(blk[i], blk[j]))], i + j * kk) for i in range(kk) for j in range(kk)])
        lhs = lhs + sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(deg), kk * kk)) @ cp.vec(Bm.T @ G @ Bm, order="F")
    cons.append(lhs == np.array([float(coef.get(g, 0)) / scale for g in deg]))
    pr = cp.Problem(cp.Maximize(eps), cons)
    try: pr.solve(solver=cp.CLARABEL); val = eps.value
    except Exception as ex: val = None
    return val, info
if __name__ == "__main__":
    for S in [Fr(1, 10), Fr(3, 100), Fr(1, 100), Fr(3, 1000), Fr(0)]:
        val, info = run(S)
        print(f"S={float(S):.3f}: rescaled-Gram margin {val if val is None else f'{val:+.3e}'}   blocks (dim W0, dim W1): {[(i[1], i[2]) for i in info]}", flush=True)
