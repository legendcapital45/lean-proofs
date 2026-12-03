"""Soundness check: the actual row value B_h(s) = h(s)^-1 int |R(s,u)| h(s-u) du at sample points s (trapezoid rule
on a u-grid of step 1/4096 over [-U, U], R from the same formulas at thin points), to compare with rigorous bounds."""
import os, sys, numpy as np
sys.path.insert(0, os.getcwd())
os.environ.setdefault("BMV_ORDER", "2")
import partB_n as PB, rig
from fractions import Fraction as Fr
from ivec import IV
n = int(sys.argv[1]); svals = [float(x) for x in sys.argv[2].split(",")]
PB._init(n); M = PB._G["M"]; cfg = PB._G["cfg"]; ETA, LAM = cfg["ETA"], cfg["LAM"]
MU = PB._G["MU"]; VS = PB._G["VS"]; W = PB._G["W"]; U = PB.U

def R_pts(s, u, sign):
    ex = lambda x, c: rig.exp_iv(x, c)
    P, Wv, E, Eh = ex(-s, 1), ex(s, 1), ex(u, 1), ex(u, Fr(1, 2))
    kap = rig.F2hat_auto(M, None, ex(u, Fr(-sign, 3)), alpha_zero=True) * ex(u, Fr(sign * (n - 4), 2))
    k = (kap + ex(u, -sign * LAM) * IV.const(ETA)) / M.cn
    dw = PB.dfun2(M, P, Wv); mt = None
    if MU is not None:
        dw = dw * (MU.point(s) + 1); mt = MU.point(s - u) + 1
    R = PB.Rfun2(M, n, P, Wv, E, Eh, dw, k, sign, "P" if s[0] >= 0 else "w", mt)
    for V in VS:
        R = R - V.point(s) * V.point(s - u)
    return (R.lo + R.hi) / 2

for s0 in svals:
    tot = 0.0
    for sign in (+1, -1):
        uu = np.arange(0, U * 4096 + 1) / 4096.0 * sign
        vals = []
        for c in range(0, len(uu), 20000):
            us = uu[c:c + 20000]; ss = np.full(len(us), s0)
            vals.append(np.abs(R_pts(ss, us, sign)) * W.h(ss - us))
        f = np.concatenate(vals)
        tot += (np.sum(f) - 0.5 * (f[0] + f[-1])) / 4096.0
    print(f"n={n} s={s0}: float row value {tot / W.h(np.array([s0]))[0]:.4f}", flush=True)
