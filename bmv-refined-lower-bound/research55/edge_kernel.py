"""At the edge y = z (face B21 = B31 = 0), find the forced kernel of the SOS Gram matrix: solve the feasibility
SDP (interior point -> relative interior of the optimal face), then count eigenvalues below a gap."""
import sys, itertools as it, numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
from scipy.optimize import linprog
import boxes, sos_cert as SC, split_test as ST
def reduced(model, coef, face):
    mons = sorted(e for e in it.product(range(6), repeat=model.nv) if sum(e) == 5)
    P = np.array([list(e) for e in coef], float); A_eq = np.vstack([P.T, np.ones(len(P))])
    keep = [m for m in mons if linprog(np.zeros(len(P)), A_eq=A_eq, b_eq=np.concatenate([2 * np.array(m, float), [1.0]]),
                                        bounds=(0, None), method="highs").status == 0]
    cls = lambda e: tuple(sum(e[v] for v in grp) % 2 for grp in model.groups)
    blocks = {}
    for e in keep: blocks.setdefault(cls(e), []).append(e)
    pts = ST.face_points(model, face) if face != "full" else model.zero_points(60); red = {}
    for key, blk in blocks.items():
        basis = SC.nullspace_exact([[SC.mono_val(e, p) for e in blk] for p in pts])
        if basis: red[key] = (blk, basis)
    return red
def feas(coef, red):
    keys = list(red); deg = sorted(set(tuple(x + y for x, y in zip(p, q)) for k in keys for p in red[k][0] for q in red[k][0]) | set(coef))
    gidx = {g: r for r, g in enumerate(deg)}; scale = float(max(abs(v) for v in coef.values()))
    cons = []; lhs = 0; Gs = {}
    for k in keys:
        blk, basis = red[k]; Nb = np.array([[float(x) for x in v] for v in basis]).T; kk, r = Nb.shape
        G = cp.Variable((r, r), symmetric=True); Gs[k] = G; cons.append(G >> 0)
        rows, cols = zip(*[(gidx[tuple(x + y for x, y in zip(blk[i], blk[j]))], i + j * kk) for i in range(kk) for j in range(kk)])
        lhs = lhs + sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(deg), kk * kk)) @ cp.vec(Nb @ G @ Nb.T, order="F")
    cons.append(lhs == np.array([float(coef.get(g, 0)) / scale for g in deg]))
    cp.Problem(cp.Minimize(0), cons).solve(solver=cp.CLARABEL)
    return {k: G.value for k, G in Gs.items()}
if __name__ == "__main__":
    kind = sys.argv[1]; y, z = sys.argv[2], sys.argv[3]; face = sys.argv[4] if len(sys.argv) > 4 else "edge0"
    model = SC.Model(kind); W = boxes.W_polys(model); d = ST.delta_vec(y, z)
    coef = boxes.E_of(d, W); red = reduced(model, coef, face); Gs = feas(coef, red)
    tot = 0
    for k, G in Gs.items():
        ev = np.sort(np.linalg.eigvalsh(G)); lg = np.log10(np.maximum(ev, 1e-16))
        gaps = np.diff(lg); i = int(np.argmax(gaps[: len(ev) // 2 + 1])) if len(ev) > 1 else 0
        nk = i + 1 if gaps[i] > 2 else 0; tot += nk
        print(f"  block {k}: size {len(ev)}, forced-kernel estimate {nk}; eigenvalues around the gap: {np.array2string(ev[max(0, i - 1): i + 3], precision=2)}")
    print(f"[{kind}] (y,z)=({y},{z}) face {face}: total extra kernel ~ {tot}")
