"""Weighted corner chart for E_{5,5} (real B) near A = diag(1,0,0).
x = 1, y = U, z = (1-t) U.  Substitute l21 = s m21, l31 = s m31 with s^2 = U^5 t^2 (s = Y^5 t, Y = sqrt U).
Every walk weight is even in s, so W_c = sum_{p even} s^p W_{c,p}(M), M = (l11,m21,l22,m31,l32,l33), and
  Et := E / s^2 = sum_{c subset {2,3}} [Delta_c / (U^5 t^2)] W_{c,0} + sum_c sum_{p>=2} [Delta_c (U^5 t^2)^{(p-2)/2}] W_{c,p}.
All coefficients Dh_{c,p}(U,t) are polynomials.  Pointwise test: SOS margin of Et at (U,t) for U -> 0."""
import sys, time, itertools as it
from fractions import Fraction as Fr
import numpy as np, flint
import boxes, sos_cert as SC, boxcert as BC
model = SC.Model("real")
W = boxes.W_polys(model)
ctx7 = flint.fmpq_mpoly_ctx.get(("l11", "m21", "l22", "m31", "l32", "l33", "s"), "lex")
l11, m21, l22, m31, l32, l33, s = ctx7.gens()
def split_W():
    Wcp = {}
    for c, w in W.items():
        sub = w.compose(l11, s * m21, l22, s * m31, l32, l33, ctx=ctx7)
        for mono, co in sub.to_dict().items():
            mono = tuple(int(e) for e in mono); p = mono[6]
            assert p % 2 == 0, "odd power of s"
            Wcp.setdefault((c, p), {})[mono[:6]] = Fr(int(flint.fmpq(co).p), int(flint.fmpq(co).q))
    return Wcp
Wcp = split_W()
def Dex(vals): return SC.Dex(vals)
def coeffs(U, t):
    U, t = Fr(U), Fr(t); y, z = U, (1 - t) * U; a = {0: Fr(1), 1: y, 2: z}; out = {}
    for (c, p), poly in Wcp.items():
        D = Dex([a[i] for i in c])
        if p == 0:
            assert 0 not in c
            Dh = D / (U**5 * t**2)
        else:
            Dh = D * (U**5 * t**2) ** ((p - 2) // 2)
        if Dh == 0: continue
        for mono, v in poly.items(): out[mono] = out.get(mono, 0) + Dh * v
    return {m: v for m, v in out.items() if v != 0}
class WModel:
    """model interface for boxcert.facial: same variables/sign groups as the real model; custom zero points"""
    def __init__(self, U_zero=False): self.nv = 6; self.groups = model.groups; self.U_zero = U_zero
    def zero_points(self, N, seed=0):
        import random
        rnd = random.Random(seed); R = lambda: Fr(rnd.randint(-40, 40), rnd.randint(1, 9)); pts = []
        for k in range(N):
            if k % 2 == 0:            # family (a): m21 = m31 = 0, l22 l32 = 0
                p = [R(), Fr(0), R(), Fr(0), Fr(0), R()] if k % 4 == 0 else [R(), Fr(0), Fr(0), Fr(0), R(), R()]
            else:                     # family (b): l11 = 0, m21 m31 = 0, l22 l32 = 0
                p = [Fr(0), R(), R(), Fr(0), Fr(0), R()] if k % 4 == 1 else [Fr(0), Fr(0), Fr(0), R(), R(), R()]
            pts.append(p)
        return pts
if __name__ == "__main__":
    t0 = time.time(); cache = {}
    print(f"split W into {len(Wcp)} (class, s-power) pieces ({time.time()-t0:.0f}s)", flush=True)
    for (U, t) in [(Fr(1, 25), Fr(1, 2)), (Fr(1, 100), Fr(1, 2)), (Fr(1, 10**4), Fr(1, 2)), (Fr(1, 10**6), Fr(1, 2)), (Fr(1, 10**4), Fr(1, 20)), (Fr(1, 10**4), Fr(19, 20)), (Fr(1, 10**6), Fr(1))]:
        coef = coeffs(U, t)
        red = BC.facial(WModel(), coef, cache)
        eps, G = SC.solve_sdp(coef, red)
        print(f"U={float(U):.0e} t={float(t):.2f}: #monos {len(coef)}, face {sorted((k, len(b[1])) for k, b in red.items())}, margin {eps:.3e}  ({time.time()-t0:.0f}s)", flush=True)
