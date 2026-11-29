"""Probe the complex SOS margin at single eigenvalue points (diagnosing the (S,V) = (1/10, 1) failure)."""
import sys, time
from fractions import Fraction as Fr
import boxes, sos_cert as SC, boxcert as BC
model = SC.Model("complex"); W = boxes.W_polys(model); cache = {}
for a in [(1, Fr(1, 10), 0), (1, Fr(11, 100), 0), (1, Fr(3, 20), 0), (1, Fr(1, 10), Fr(1, 1000)), (1, Fr(1, 8), 0)]:
    t0 = time.time(); a = tuple(Fr(x) for x in a)
    coef = boxes.E_of({c: SC.Dex([a[i] for i in c]) for c in boxes.classes}, W)
    red = BC.facial(model, coef, cache)
    eps, G = SC.solve_sdp(coef, red)
    print(f"a={tuple(str(x) for x in a)}: #monomials {len(coef)}, face blocks {sorted((k, len(b[1])) for k, b in red.items())}, margin {eps:.3e} ({time.time()-t0:.0f}s)", flush=True)
