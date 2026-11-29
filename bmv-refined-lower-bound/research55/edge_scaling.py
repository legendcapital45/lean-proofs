"""How do the optimal Gram eigenvalues scale as S -> 0 (edge y = z)?  Real model, full face, fixed V."""
import sys, numpy as np
from fractions import Fraction as Fr
import boxes, sos_cert as SC, boxcert as BC
model = SC.Model("real"); W = boxes.W_polys(model); cache = {}
V = Fr(1, 2)
rows = []
for S in [Fr(1, 10), Fr(3, 100), Fr(1, 100), Fr(3, 1000)]:
    y, z = 1 - V + V * S, 1 - V
    d = {c: SC.Dex([{0: Fr(1), 1: y, 2: z}[i] for i in c]) for c in boxes.classes}
    coef = boxes.E_of(d, W); red = BC.facial(model, coef, cache)
    eps, G = SC.solve_sdp(coef, red)
    ev = np.sort(np.concatenate([np.linalg.eigvalsh(g) for g in G.values()])) / max(abs(float(v)) for v in coef.values())
    rows.append((float(S), eps, ev))
    print(f"S={float(S):.3f}: margin {eps:+.2e}; smallest 12 normalized eigenvalues: {np.array2string(ev[:12], precision=1)}", flush=True)
# fit exponents of the k-th smallest eigenvalue vs S
Ss = np.log10([r[0] for r in rows])
for k in range(12):
    vals = np.log10(np.maximum([r[2][k] for r in rows], 1e-18))
    slope = np.polyfit(Ss, vals, 1)[0]
    print(f"  eigenvalue #{k+1}: scales like S^{slope:.2f}")
