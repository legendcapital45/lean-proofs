"""Facial reduction = (zero set Z of E) + (Newton polytope): squares may only use degree-5 monomials m with
2m in Newt(E) (Reznick), and must vanish on Z.  Then the strict-feasibility SDP."""
import sys, time, pickle
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog
import exact_point as X
def half_newton(coef):
    P = np.array([list(e) for e, c in coef.items() if c != 0], float)     # E's exponents
    keep = set()
    for m in X.mons:
        target = 2 * np.array(m, float)
        # find lambda >= 0, sum lambda = 1, P^T lambda = target
        A_eq = np.vstack([P.T, np.ones(len(P))]); b_eq = np.concatenate([target, [1.0]])
        r = linprog(np.zeros(len(P)), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        if r.status == 0: keep.add(m)
    return keep
def reduced_blocks(coef):
    keep = half_newton(coef); pts = X.zero_points(60); red = {}; sizes = {}
    for key, blk in X.blocks.items():
        cols = [i for i, e in enumerate(blk) if e in keep]
        rows = [[X.mono_val(blk[i], p) for i in cols] for p in pts]
        basis = X.nullspace_exact(rows) if cols else []
        full = []
        for v in basis:
            w = [Fr(0)] * len(blk)
            for t, i in enumerate(cols): w[i] = v[t]
            full.append(w)
        red[key] = full; sizes[key] = (len(blk), len(cols), len(full))
    return red, sizes, len(keep)
if __name__ == "__main__":
    a = (Fr(1), Fr(1, 2), Fr(1, 4)) if len(sys.argv) < 3 else (Fr(1), Fr(sys.argv[1]), Fr(sys.argv[2]))
    t0 = time.time(); coef = X.E_coeffs(a)
    red, sizes, nk = reduced_blocks(coef)
    print(f"monomials with 2m in Newt(E): {nk}/252;  block sizes full -> Newton -> Newton+zero-set:",
          {k: "%d->%d->%d" % s for k, s in sizes.items()}, flush=True)
    st, ep, Gs, scale, missing = X.sdp(coef, red)
    print(f"a={tuple(str(x) for x in a)}: SDP {st}, max eps = {ep:+.4e}  ({time.time()-t0:.0f}s)", flush=True)
    for key, G in Gs.items():
        ev = np.sort(np.linalg.eigvalsh(G)); print("   ", key, f"size {len(ev)} smallest eigenvalues {np.array2string(ev[:4], precision=2)}")
    pickle.dump({"a": a, "red": red, "G": Gs, "scale": scale, "eps": ep}, open(f"newton_point_{a[1]}_{a[2]}.pkl".replace("/", "-"), "wb"))
