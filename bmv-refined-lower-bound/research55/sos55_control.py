"""Control for sos55.py: E' = E - delta*scale*(l11^10 + l22^10 + l33^10) is negative at diagonal L, so it is not
SOS; the SDP's max eps must come out clearly negative.  Also re-run the unperturbed E at the same point."""
import sys, time
import numpy as np, cvxpy as cp, scipy.sparse as sp
import sos55 as S
def run(a, delta):
    E = S.Epoly(a); dct = {tuple(int(x) for x in k): float(v) for k, v in E.to_dict().items()}
    scale = max(abs(v) for v in dct.values())
    for v in (0, 2, 5):
        e = [0] * 6; e[v] = 10; e = tuple(e); dct[e] = dct.get(e, 0.0) - delta * scale
    eps = cp.Variable(); cons = [eps <= 1]; lhs = 0
    for key, blk in S.blocks.items():
        k = len(blk); Q = cp.Variable((k, k), symmetric=True); cons.append(Q - eps * np.eye(k) >> 0)
        rows, cols = [], []
        for i in range(k):
            for j in range(k):
                rows.append(S.gidx[tuple(x + y for x, y in zip(blk[i], blk[j]))]); cols.append(i + j * k)
        lhs = lhs + sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(S.deg10), k * k)) @ cp.vec(Q, order="F")
    cons.append(lhs == np.array([dct.get(g, 0.0) / scale for g in S.deg10]))
    pr = cp.Problem(cp.Maximize(eps), cons); pr.solve(solver=cp.CLARABEL)
    return pr.status, float(eps.value)
for delta in [0.0, 1e-6, 1e-4, 1e-2]:
    t0 = time.time(); st, ep = run((1.0, 0.5, 0.25), delta)
    print(f"delta={delta:g}: {st}, max eps = {ep:+.3e}  ({time.time()-t0:.0f}s)", flush=True)
