"""Facial reduction by the ideal I = (B21, B31, B32) of the off-diagonal entries of B = L L^T
(B21 = l11 l21, B31 = l11 l31, B32 = l21 l31 + l22 l32): squares are taken from I_5 (degree-5 part), per
column-parity block.  Then the same strict-feasibility SDP as exact_point.py."""
import itertools, sys, time, pickle
from fractions import Fraction as Fr
import numpy as np, flint
import exact_point as X
gens = [{(1, 1, 0, 0, 0, 0): Fr(1)}, {(1, 0, 0, 1, 0, 0): Fr(1)}, {(0, 1, 0, 1, 0, 0): Fr(1), (0, 0, 1, 0, 1, 0): Fr(1)}]
mons3 = sorted(e for e in itertools.product(range(4), repeat=6) if sum(e) == 3)
def ideal_blocks():
    red = {}
    for key, blk in X.blocks.items():
        idx = {e: i for i, e in enumerate(blk)}; vecs = []
        for gq in gens:
            for m in mons3:
                v = [Fr(0)] * len(blk); ok = False
                for e, c in gq.items():
                    t = tuple(x + y for x, y in zip(e, m))
                    if t in idx: v[idx[t]] += c; ok = True
                if ok and any(v): vecs.append(v)
        if not vecs: red[key] = []; continue
        M = flint.fmpq_mat(len(vecs), len(blk), [flint.fmpq(x.numerator, x.denominator) for v in vecs for x in v])
        R, rank = M.rref()
        red[key] = [[Fr(int(flint.fmpq(R[i, j]).p), int(flint.fmpq(R[i, j]).q)) for j in range(len(blk))] for i in range(rank)]
    return red
if __name__ == "__main__":
    a = (Fr(1), Fr(1, 2), Fr(1, 4)) if len(sys.argv) < 3 else (Fr(1), Fr(sys.argv[1]), Fr(sys.argv[2]))
    t0 = time.time(); coef = X.E_coeffs(a)
    red = ideal_blocks()
    print("block sizes  full -> ideal I_5:", {k: f"{len(X.blocks[k])}->{len(v)}" for k, v in red.items()}, flush=True)
    st, ep, Gs, scale, missing = X.sdp(coef, red)
    print(f"a={tuple(str(x) for x in a)}: SDP {st}, max eps = {ep:+.4e}  ({time.time()-t0:.0f}s)", flush=True)
    for key, G in Gs.items():
        ev = np.sort(np.linalg.eigvalsh(G)); print("   ", key, f"size {len(ev)} smallest eigenvalues {np.array2string(ev[:4], precision=2)}")
    pickle.dump({"a": a, "red": red, "G": Gs, "scale": scale, "eps": ep}, open(f"ideal_point_{a[1]}_{a[2]}.pkl".replace("/", "-"), "wb"))
