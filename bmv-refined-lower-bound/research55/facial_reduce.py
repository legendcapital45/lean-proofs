"""Iterated facial reduction (Borwein-Wolkowicz) for the SOS Gram SDP of E at the edge y = z.
Find y with Z = A^*(y) = sum_g y_g A_g >= 0, <b, y> = 0, maximise tr Z; every feasible Gram G then has
range(G) in ker(Z).  Repeat on the reduced problem until it is strictly feasible."""
import sys, itertools as it, numpy as np, cvxpy as cp
from fractions import Fraction as Fr
import boxes, sos_cert as SC, edge_kernel as EK, split_test as ST
def gram_maps(coef, red):
    """per block: basis matrix Nb (k x r) and list of degree-10 monomials; returns maps for A and A^*"""
    keys = list(red); deg = sorted(set(tuple(x + y for x, y in zip(p, q)) for k in keys for p in red[k][0] for q in red[k][0]) | set(coef))
    gidx = {g: i for i, g in enumerate(deg)}; mats = {}
    for k in keys:
        blk, basis = red[k]; Nb = np.array([[float(x) for x in v] for v in basis]).T
        kk = len(blk); Ag = {}
        for i in range(kk):
            for j in range(kk):
                g = gidx[tuple(x + y for x, y in zip(blk[i], blk[j]))]
                Ag.setdefault(g, np.zeros((kk, kk)))[i, j] += 1.0
        mats[k] = (Nb, {g: Nb.T @ M @ Nb for g, M in Ag.items()})   # reduced-basis coefficient matrices
    return keys, deg, mats
def reduce_once(coef, keys, deg, mats, Q):
    """Q[k]: current orthonormal basis (r_k x s_k) of the allowed subspace; returns new Q (or None if strictly feasible)"""
    scale = float(max(abs(v) for v in coef.values())); b = np.array([float(coef.get(g, 0)) / scale for g in deg])
    y = cp.Variable(len(deg)); Zs = {}
    cons = [b @ y == 0]
    for k in keys:
        Nb, Ag = mats[k]; Qk = Q[k]
        Z = sum(y[g] * (Qk.T @ M @ Qk) for g, M in Ag.items())
        Zs[k] = (Z + Z.T) / 2; cons.append(Zs[k] >> 0)
    tr = sum(cp.trace(Z) for Z in Zs.values()); cons.append(tr <= 1)
    pr = cp.Problem(cp.Maximize(tr), cons); pr.solve(solver=cp.CLARABEL)
    if pr.value is None or pr.value < 1e-7: return None, pr.value
    newQ = {}
    for k in keys:
        Zv = Zs[k].value; w, U = np.linalg.eigh(Zv)
        keep = U[:, w < 1e-3 * w.max()]                    # conservative: drop only clearly-forced directions
        newQ[k] = Q[k] @ keep
    return newQ, pr.value
def primal_margin(coef, keys, deg, mats, Q):
    scale = float(max(abs(v) for v in coef.values())); b = np.array([float(coef.get(g, 0)) / scale for g in deg])
    eps = cp.Variable(); cons = [eps <= 1]; lhs = np.zeros(len(deg)) * 0
    exprs = {g: 0 for g in range(len(deg))}; Gs = {}
    for k in keys:
        Nb, Ag = mats[k]; s_ = Q[k].shape[1]
        if s_ == 0: continue
        G = cp.Variable((s_, s_), symmetric=True); Gs[k] = G; cons.append(G - eps * np.eye(s_) >> 0)
        for g, M in Ag.items(): exprs[g] = exprs[g] + cp.trace((Q[k].T @ M @ Q[k]) @ G)
    for g in range(len(deg)):
        cons.append((exprs[g] if not isinstance(exprs[g], int) else 0) == b[g])
    pr = cp.Problem(cp.Maximize(eps), cons); pr.solve(solver=cp.CLARABEL)
    return pr.status, (None if eps.value is None else float(eps.value))
if __name__ == "__main__":
    kind, y, z = sys.argv[1], sys.argv[2], sys.argv[3]; face = sys.argv[4] if len(sys.argv) > 4 else "edge0"
    model = SC.Model(kind); W = boxes.W_polys(model); d = ST.delta_vec(y, z); coef = boxes.E_of(d, W)
    red = EK.reduced(model, coef, face); keys, deg, mats = gram_maps(coef, red)
    Q = {k: np.eye(len(red[k][1])) for k in keys}
    print(f"[{kind}] (y,z)=({y},{z}) face {face}: start dims {[Q[k].shape[1] for k in keys]}", flush=True)
    for it_ in range(8):
        newQ, val = reduce_once(coef, keys, deg, mats, Q)
        if newQ is None: print(f"  round {it_}: no further reduction (max tr Z = {val})"); break
        st, m_ = primal_margin(coef, keys, deg, mats, newQ)
        print(f"  round {it_}: tr Z = {val:.3e}; dims {[Q[k].shape[1] for k in keys]} -> {[newQ[k].shape[1] for k in keys]}; reduced primal: {st}, margin {m_}", flush=True)
        if m_ is None or st not in ("optimal", "optimal_inaccurate"): print("  (reduction too aggressive; stopping)"); break
        Q = newQ
        if m_ > 1e-6: print("  -> strictly feasible on the reduced face"); break
    np.save(f"edgeQ_{kind}_{y}_{z}.npy".replace("/", "-"), np.array([Q[k] for k in keys], dtype=object), allow_pickle=True)
