"""PART (B_n), rigorous:  the weighted Schur bound for the w > 0 operator of the (n,3) kernel.

Setting (log coordinates, homogeneity; a = 1, row variable s = log w', w' = a/x):
  Phi(w',u) = c^{n-4} F2hat(alpha,beta) e^{u/2} / sqrt(rho1(w';w'+1) rho1(w';w'+e^u)),
      b = w' + min(1,e^u),  c = w' + max(1,e^u),  alpha = (w'/c)^{1/3},  beta = (b/c)^{1/3},
      rho1(w';x) = x^{n-3} rho1hat((w'/x)^{1/3});
  k(u) = (kappa(u) + ETA e^{-LAM|u|}) / c_n,   kappa(u) = e^{(n-4)|u|/2} F2hat(0, e^{-|u|/3}),   c_n = rho1hat(0);
  d(v)^2 = F2hat(alpha_v, 1) / ((v+1) rho1hat(alpha_v)) * c_n / kappa(0),   alpha_v = (v/(v+1))^{1/3};
  R(s,u) = Phi(w',u) - d(w') d(w' e^{-u}) k(u)       (symmetric kernel in the original log coordinates).
With the PSD comparison operator D (k*) D (part A: k is positive definite), T_1 = D(k*)D + R >= -||R||, and by the
weighted Schur test with any positive weight h,
  ||R|| <= sup_s  B_h(s),   B_h(s) = (1/h(s)) int |R(s,u)| h(s-u) du.
This program proves sup_s B_h(s) < 1 for the piecewise-linear weight h of weight_n{n}.json:
 (B1) s in [SMIN, SMAX] (plus the box w' in [0, e^SMIN]), |u| <= U: first-order mean-value enclosures
      R(box) in R(mid) + dR/ds(box) [-ds/2,ds/2] + dR/du(box) [-du/2,du/2]  (interval automatic differentiation);
 (B1') with BMV_ORDER=2 (regular s-boxes): in addition the second-order Taylor form with the thin value and gradient
      at the box midpoint m and a box enclosure H of the Hessian (hdualiv.HDual).  With c(s) = R(m) + R_s(m)(s - s_m),
      C = max |c|, g = |R_u(m)|, delta = du/2, for every s in the s-box
        int_{u-box} |R(s,u)| du <= L(C, g) + du |H_ss| ds^2/8 + |H_su| (ds/2) du^2/4 + |H_uu| du^3/24,
        L(C, g) = du C if C >= g delta, else (C^2 + g^2 delta^2)/g      (the exact maximum of int |c + g' t| dt
      over |c| <= C, |g'| <= g, t in [-delta, delta]).  Valid where R is C^2 on the box: the piecewise-linear factors
      (multiplier, rank-one terms) must have no node inside, else only the first-order bound is used.  Each box
      contributes min(first-order, second-order).
 (B2) tails |u| > U, from |F2hat(alpha,beta)| <= M beta^{2(n-3)} and rho1hat >= c_min (consts_n{n}.json, part C);
 (B3) w' >= e^SMAX, from the same bounds.
s-boxes on which an enclosure cannot be evaluated get the bound inf (listed in the log; the run then fails) instead of
aborting the run.  Environment: BMV_U, BMV_SMAX, BMV_SMIN (default -60, needs SMIN <= -U - 10), BMV_GRID, BMV_ORDER, ...
usage: python partB_n.py n [procs] [final]"""
import sys, time, json, math, numpy as np
from fractions import Fraction as Fr
from multiprocessing import Pool
import flint
from flint import arb
from ivec import IV
from dualiv import Dual
from hdualiv import HDual
import rig

N = int(sys.argv[1]) if __name__ == "__main__" else None
import os as _os
SMIN = int(_os.environ.get("BMV_SMIN", -60))   # regular s-boxes start at SMIN; the rows w' < e^SMIN form one first-order box
SMAX = int(_os.environ.get("BMV_SMAX", 40))   # rows with w' > e^SMAX are handled by the far-field bound (B3)
U = int(_os.environ.get("BMV_U", 40))         # |u| > U is handled by the tail bound (B2)
# on the box w' < e^SMIN the first-order enclosure of d(w' e^{-u}) covers v = w' e^{-u} in [0, e^{SMIN+U}]; it must stay
# thin there (F2hat(alpha_v, 1) > 0 is enclosed over alpha_v in [0, e^{(SMIN+U)/3}]).  U = 60 with SMIN = -60 gives
# alpha_v up to 0.79 and an enclosure of d^2 containing negative numbers (the first n = 12 run stopped there).
assert SMIN + U <= -10, "need SMIN <= -U - 10 (set BMV_SMIN)"


import os
UF = int(os.environ.get("BMV_UF", 256))   # u-boxes of width 1/UF on [-8,8] (1/32 beyond)
SF = int(os.environ.get("BMV_SF", 128))   # s-boxes of width 1/SF on [-16,16] (1/8 beyond)


GRID = os.environ.get("BMV_GRID", "standard")
RESCALE = os.environ.get("BMV_RESCALE", "0") == "1"   # 1: overflow-free form of the scale factor in Rfun, Rfun2 (odd n;
                                                     # needed for n >= 15, where x^{n-3} overflows double precision)
TAG = os.environ.get("BMV_TAG", "")             # suffix for the per-box results file partB_n{n}{TAG}_B1.json (cross-check runs)
ORDER = int(os.environ.get("BMV_ORDER", 1))   # 2: second-order Taylor bounds on regular boxes (B1'), min with first order
FAR_F = int(os.environ.get("BMV_FARF", 1))    # the box w' < e^SMIN uses the u-boxes split FAR_F-fold (a power of 2: dyadic,
assert FAR_F >= 1 and FAR_F & (FAR_F - 1) == 0  # exact nodes).  n >= 12: there the first-order u-term of the clean forms
                                                # near beta = 1/2 is loose (its sum grows with the box width)
rig.FASTPOLY = ORDER == 2                      # polynomials of Dual/HDual arguments by Horner-with-derivatives + chain rule


def u_nodes():
    if GRID in ("fine6", "fine7"):   # n >= 11: 1/1024 on [0,2.5], 1/4096 on [2.5,4], 1/2048 on [4,12], 1/256 on [12,20], 1/32 on [20,U]
        return np.concatenate([np.arange(0, int(2.5 * 1024) + 1) / 1024.0, 2.5 + np.arange(1, int(1.5 * 4096) + 1) / 4096.0,
                               4 + np.arange(1, 8 * 2048 + 1) / 2048.0, 12 + np.arange(1, 8 * 256 + 1) / 256.0,
                               20 + np.arange(1, (U - 20) * 32 + 1) / 32.0])
    if GRID == "fine5":       # n >= 11: 1/1024 on [0,4], 1/2048 on [4,7], 1/256 on [7,20], 1/32 on [20,U]
        return np.concatenate([np.arange(0, 4 * 1024 + 1) / 1024.0, 4 + np.arange(1, 3 * 2048 + 1) / 2048.0,
                               7 + np.arange(1, 13 * 256 + 1) / 256.0, 20 + np.arange(1, (U - 20) * 32 + 1) / 32.0])
    if GRID == "fine4":       # 1/2048 on [0,4], 1/256 on [4,20], 1/32 on [20,U]
        return np.concatenate([np.arange(0, 4 * 2048 + 1) / 2048.0, 4 + np.arange(1, 16 * 256 + 1) / 256.0,
                               20 + np.arange(1, (U - 20) * 32 + 1) / 32.0])
    if GRID in ("fine2", "fine3"):   # 1/1024 on [0,4], 1/256 on [4,20], 1/32 on [20,U]
        return np.concatenate([np.arange(0, 4 * 1024 + 1) / 1024.0, 4 + np.arange(1, 16 * 256 + 1) / 256.0,
                               20 + np.arange(1, (U - 20) * 32 + 1) / 32.0])
    if GRID == "fine":        # 1/1024 on [0,4], 1/256 on [4,8], 1/32 on [8,U]
        return np.concatenate([np.arange(0, 4 * 1024 + 1) / 1024.0, 4 + np.arange(1, 4 * 256 + 1) / 256.0,
                               8 + np.arange(1, (U - 8) * 32 + 1) / 32.0])
    a = np.arange(0, 8 * UF + 1) / UF
    b = 8 + np.arange(1, (U - 8) * 32 + 1) / 32.0
    return np.concatenate([a, b])


def s_nodes():
    if GRID in ("fine4", "fine6"):   # as fine3, with 1/1024 on [-6,10]
        return np.concatenate([SMIN + np.arange(0, (-16 - SMIN) * 8) / 8.0, -16 + np.arange(0, 10 * 128) / 128.0,
                               -6 + np.arange(0, 16 * 1024) / 1024.0, 10 + np.arange(0, 14 * 128) / 128.0,
                               24 + np.arange(0, (SMAX - 24) * 8 + 1) / 8.0])
    if GRID in ("fine3", "fine5", "fine7"):   # as fine2, but 1/128 on [10,24] (n >= 10: coarse boxes there inflate the s-term)
        return np.concatenate([SMIN + np.arange(0, (-16 - SMIN) * 8) / 8.0, -16 + np.arange(0, 10 * 128) / 128.0,
                               -6 + np.arange(0, 16 * 512) / 512.0, 10 + np.arange(0, 14 * 128) / 128.0,
                               24 + np.arange(0, (SMAX - 24) * 8 + 1) / 8.0])
    if GRID == "fine2":       # 1/8 on [SMIN,-16], 1/128 on [-16,-6], 1/512 on [-6,10], 1/128 on [10,16], 1/8 on [16,SMAX]
        return np.concatenate([SMIN + np.arange(0, (-16 - SMIN) * 8) / 8.0, -16 + np.arange(0, 10 * 128) / 128.0,
                               -6 + np.arange(0, 16 * 512) / 512.0, 10 + np.arange(0, 6 * 128) / 128.0,
                               16 + np.arange(0, (SMAX - 16) * 8 + 1) / 8.0])
    if GRID == "fine":        # 1/8 on [SMIN,-16], 1/128 on [-16,-6], 1/512 on [-6,6], 1/128 on [6,16], 1/8 on [16,SMAX]
        return np.concatenate([SMIN + np.arange(0, (-16 - SMIN) * 8) / 8.0, -16 + np.arange(0, 10 * 128) / 128.0,
                               -6 + np.arange(0, 12 * 512) / 512.0, 6 + np.arange(0, 10 * 128) / 128.0,
                               16 + np.arange(0, (SMAX - 16) * 8 + 1) / 8.0])
    a = SMIN + np.arange(0, (-16 - SMIN) * 8) / 8.0
    b = -16 + np.arange(0, 32 * SF) / SF
    c = 16 + np.arange(0, (SMAX - 16) * 8 + 1) / 8.0
    return np.concatenate([a, b, c])


def load_cfg(n):
    cfg = json.load(open(os.environ.get("BMV_WEIGHT", f"weight_n{n}.json")))   # BMV_WEIGHT: an alternative design file
    cfg["ETA"] = Fr(cfg["eta"]).limit_denominator(1000); cfg["LAM"] = Fr(cfg["lam"]).limit_denominator(1000)
    return cfg


class Side:
    """u-boxes on one side of 0 (sign = +1: u in [0,U]; sign = -1: u in [-U,0]); exponentials from Arb."""
    def __init__(self, n, sign, ETA, LAM, M, nodes=None, second=True):
        nodes = u_nodes() if nodes is None else nodes; a, b = nodes[:-1], nodes[1:]
        self.sign = sign
        if sign > 0: self.u0, self.u1 = a, b
        else: self.u0, self.u1 = -b, -a
        self.du = self.u1 - self.u0; self.um = (self.u0 + self.u1) / 2
        K = len(self.u0); self.K = K
        z = IV.point(np.zeros(K))
        def expo(c):
            """e^{c u}: (Dual over the box with d/du, thin IV at the midpoint)"""
            e0, e1, em = rig.exp_iv(self.u0, c), rig.exp_iv(self.u1, c), rig.exp_iv(self.um, c)
            box = IV(np.minimum(e0.lo, e1.lo), np.maximum(e0.hi, e1.hi))
            return Dual(box, (z, box * IV.const(Fr(c)))), em
        self.E, self.Em = expo(1)                       # e^u
        self.Ei, self.Eim = expo(-1)                    # e^{-u}
        self.Eh, self.Ehm = expo(Fr(1, 2))              # e^{u/2}
        self.E3i, self.E3im = expo(Fr(-1, 3))           # e^{-u/3}
        self.Ab, self.Abm = expo(Fr(-sign, 3))          # e^{-|u|/3}
        self.Eps, self.Epsm = expo(-sign * LAM)          # e^{-LAM|u|}
        if n != 4: self.Pk, self.Pkm = expo(Fr(sign * (n - 4), 2))   # e^{(n-4)|u|/2}
        # kappa(u) on the boxes (Dual, s-derivative 0) and at the midpoints
        kb = rig.F2hat_auto(M, None, self.Ab, alpha_zero=True); km = rig.F2hat_auto(M, None, self.Abm, alpha_zero=True)
        if n != 4: kb = kb * self.Pk; km = km * self.Pkm
        self.kap, self.kapm = kb, km
        self.k = (kb + self.Eps * IV.const(ETA)) / M.cn
        self.km = (km + self.Epsm * IV.const(ETA)) / M.cn
        if ORDER == 2 and second:
            self.U2 = u_inputs2(n, sign, ETA, LAM, M, self.u0, self.u1)
            if REF_DEPTH == 1:                 # children of every base box, for the vectorised refinement
                tt = np.arange(REF_U + 1) / REF_U
                nodes = self.u0[:, None] + (self.u1 - self.u0)[:, None] * tt[None, :]      # dyadic: exact
                self.U2f = u_inputs2(n, sign, ETA, LAM, M, nodes[:, :-1].ravel(), nodes[:, 1:].ravel())


def u_inputs2(n, sign, ETA, LAM, M, u0, u1):
    """second-order inputs on the u-boxes [u0, u1] of one side (exponentials from Arb): HDual over each box (variables
    s, u) and Dual at its midpoint of e^u, e^{u/2} and k(u) = (kappa(u) + ETA e^{-LAM|u|}) / c_n"""
    um = (u0 + u1) / 2; K = len(u0); z = IV.point(np.zeros(K))
    def ex(c):
        e0, e1, em = rig.exp_iv(u0, c), rig.exp_iv(u1, c), rig.exp_iv(um, c)
        box = IV(np.minimum(e0.lo, e1.lo), np.maximum(e0.hi, e1.hi)); cc = IV.const(Fr(c))
        return (HDual(box, (z, box * cc), {(0, 0): z, (0, 1): z, (1, 1): box * (cc * cc)}), Dual(em, (z, em * cc)))
    E2, Em1 = ex(1); Eh2, Ehm1 = ex(Fr(1, 2))
    Ab2, Abm1 = ex(Fr(-sign, 3)); Eps2, Epsm1 = ex(-sign * LAM)
    kb2 = rig.F2hat_auto(M, None, Ab2, alpha_zero=True); km1 = rig.F2hat_auto(M, None, Abm1, alpha_zero=True)
    if n != 4:
        Pk2, Pkm1 = ex(Fr(sign * (n - 4), 2)); kb2 = kb2 * Pk2; km1 = km1 * Pkm1
    return dict(sign=sign, u0=u0, u1=u1, um=um, du=u1 - u0, K=K, E2=E2, Em1=Em1, Eh2=Eh2, Ehm1=Ehm1,
                k2=(kb2 + Eps2 * IV.const(ETA)) / M.cn, km1=(km1 + Epsm1 * IV.const(ETA)) / M.cn)


def dfun(M, v, v3):
    """d(v) for v (and v3 = v^{1/3}) in IV or Dual arithmetic"""
    from dualiv import cbrt
    al = v3 / cbrt(v + 1)
    q = M.F2hat_b1(al) / ((v + 1) * M.rho1hat(al)) * (M.cn / M.kap0)
    return q.sqrt()


def scale_factor(n, sign, x1, x2):
    """c^{n-4} / (x1 x2)^{(n-3)/2} without large intermediate powers.  c = x2 for sign > 0 and c = x1 for sign < 0
    (in Rfun and Rfun2), so the factor is  x2^{(n-5)/2} / x1^{(n-3)/2}  resp.  x1^{(n-5)/2} / x2^{(n-3)/2}:  integer
    powers for odd n, at most (2 e^{max(U,SMAX)})^{(n-3)/2} in size (e^{420} for n = 15 at e^70), and x1, x2 each
    occur once (no interval dependency).
    Even n: half-integer powers, written as  x_c^{(n-6)/2} / x_o^{(n-4)/2} * sqrt(x_c / x_o)."""
    assert n >= 5, "BMV_RESCALE needs n >= 5"
    num, den = (x2, x1) if sign > 0 else (x1, x2)
    if n % 2 == 1:
        return num ** ((n - 5) // 2) / den ** ((n - 3) // 2) if n > 5 else 1 / den ** ((n - 3) // 2)
    return num ** ((n - 6) // 2) / den ** ((n - 4) // 2) * (num / den).sqrt() if n > 6 else (num / den).sqrt() / den


def Rfun(M, n, sd, w, w3, dw, E, Ei, Eh, E3i, k, sign):
    """R on one side; w, w3 = w^{1/3}: IV or Dual; dw = d(w); E = e^u, Ei = e^{-u}, Eh = e^{u/2}, E3i = e^{-u/3}"""
    from dualiv import cbrt
    if sign > 0: b = w + 1; c = w + E
    else: b = w + E; c = w + 1
    c3 = cbrt(c)
    al = w3 / c3; be = cbrt(b) / c3
    F2 = rig.F2hat_auto(M, al, be)
    if RESCALE:
        x1, x2 = w + 1, w + E
        r1 = M.rho1hat(w3 / cbrt(x1)); r2 = M.rho1hat(w3 / cbrt(x2))
        Phi = F2 * Eh * scale_factor(n, sign, x1, x2) / (r1 * r2).sqrt()
    else:
        if n != 4: F2 = F2 * c ** (n - 4)
        x1, x2 = w + 1, w + E
        r1 = M.rho1hat(w3 / cbrt(x1)); r2 = M.rho1hat(w3 / cbrt(x2))
        if n != 3:
            r1 = r1 * x1 ** (n - 3); r2 = r2 * x2 ** (n - 3)
        Phi = F2 * Eh / (r1 * r2).sqrt()
    v = w * Ei; v3 = w3 * E3i
    return Phi - dw * dfun(M, v, v3) * k


def dfun2(M, P, Wv):
    """d(w) on a regular s-box from P = e^{-s}, Wv = e^s:  alpha_w^3 = 1/(1+P)  (single occurrence: no dependency)"""
    from dualiv import cbrt
    al = cbrt(1 / (1 + P))
    return (M.F2hat_b1(al) / ((Wv + 1) * M.rho1hat(al)) * (M.cn / M.kap0)).sqrt()


def Rfun2(M, n, P, Wv, E, Eh, dw, k, sign, regime="P", mt=None):
    """R on regular boxes in the monotone variables P = e^{-s}, T = e^{u-s} = E P (no interval dependency in alpha,
    beta):  u >= 0: alpha^3 = 1/(1+T), beta^3 = (1+P)/(1+T);  u <= 0: alpha^3 = 1/(1+P), beta^3 = (1+T)/(1+P);
    rho1 arguments (w/x)^{1/3} with w/(w+1) = 1/(1+P), w/(w+e^u) = 1/(1+T);  d(w e^{-u}): alpha_v^3 = 1/(1+T),
    v + 1 = 1 + 1/T.  beta^3 is computed from P when s >= 0 (P <= 1) and from w = e^s when s <= 0 (w <= 1), so that
    no derivative is a difference of huge terms."""
    from dualiv import cbrt
    T = E * P
    iP = 1 / (1 + P); iT = 1 / (1 + T)
    if sign > 0:
        a3, c = iT, Wv + E
        b3 = (1 + P) * iT if regime == "P" else (Wv + 1) / (Wv + E)
    else:
        a3, c = iP, Wv + 1
        b3 = (1 + T) * iP if regime == "P" else (Wv + E) / (Wv + 1)
    F2 = rig.F2hat_auto(M, cbrt(a3), cbrt(b3))
    if RESCALE:
        x1, x2 = Wv + 1, Wv + E
        r1 = M.rho1hat(cbrt(iP)); r2 = M.rho1hat(cbrt(iT))
        Phi = F2 * Eh * scale_factor(n, sign, x1, x2) / (r1 * r2).sqrt()
    else:
        if n != 4: F2 = F2 * c ** (n - 4)
        x1, x2 = Wv + 1, Wv + E
        r1 = M.rho1hat(cbrt(iP)); r2 = M.rho1hat(cbrt(iT))
        if n != 3:
            r1 = r1 * x1 ** (n - 3); r2 = r2 * x2 ** (n - 3)
        # n >= 10: sqrt(r1) sqrt(r2) avoids float64 overflow of r1 r2 at the largest scales (w', e^u ~ e^50);
        # n <= 9 keeps the original form so that the published logs reproduce exactly
        Phi = F2 * Eh / ((r1 * r2).sqrt() if n <= 9 else r1.sqrt() * r2.sqrt())
    alv = cbrt(iT)
    dv = (M.F2hat_b1(alv) / ((1 + 1 / T) * M.rho1hat(alv)) * (M.cn / M.kap0)).sqrt()
    if mt is not None:
        dv = dv * mt                       # optional multiplier: d = d0 * m
    return Phi - dw * dv * k


class Weight:
    def __init__(self, cfg):
        self.vals = np.array(cfg["vals"], float); self.S0, self.DS, self.FL = cfg["S0"], cfg["DS"], cfg["FLOOR"]
        self.nodes = self.S0 + self.DS * np.arange(len(self.vals))
    def h(self, x):
        return np.maximum(self.FL, np.interp(x, self.nodes, self.vals, left=self.FL, right=self.FL))
    def ext(self, a, b, fn):
        """max (fn = np.maximum) or min (np.minimum) of h over [a, b] (arrays); intervals shorter than DS"""
        out = fn(self.h(a), self.h(b))
        k = np.ceil((a - self.S0) / self.DS).astype(int)
        inside = (k >= 0) & (k < len(self.vals)) & (self.S0 + k * self.DS < b)
        kk = np.clip(k, 0, len(self.vals) - 1)
        out = np.where(inside, fn(out, self.vals[kk]), out)
        return out


_G = {}


def _init(n):
    cfg = load_cfg(n); M = rig.rmodel(n)
    _G.update(n=n, M=M, cfg=cfg, sides=[Side(n, +1, cfg["ETA"], cfg["LAM"], M), Side(n, -1, cfg["ETA"], cfg["LAM"], M)],
              W=Weight(cfg), VS=[rig.PLin(t["x0"], t["dx"], t["ys"]) for t in (cfg["vs"] if "vs" in cfg else [cfg["v"]] if "v" in cfg else [])],
              MU=(rig.PLin(cfg["m"]["x0"], cfg["m"]["dx"], cfg["m"]["ys"]) if "m" in cfg else None))


def far_sides():
    """u-boxes for the box w' < e^SMIN: the standard ones, or with BMV_FARF = F each split into F equal dyadic parts
    (first-order inputs only; built once, by the worker that gets this box)"""
    if "far" not in _G:
        if FAR_F == 1:
            _G["far"] = _G["sides"]
        else:
            base = u_nodes(); t = np.arange(FAR_F) / FAR_F
            fine = np.concatenate([(base[:-1, None] + (base[1:] - base[:-1])[:, None] * t[None, :]).ravel(), base[-1:]])
            assert np.all(np.diff(fine) > 0) and set(base) <= set(fine)
            cfg = _G["cfg"]
            _G["far"] = [Side(_G["n"], sg, cfg["ETA"], cfg["LAM"], _G["M"], nodes=fine, second=False) for sg in (+1, -1)]
    return _G["far"]


def sbox(args):
    """weighted row bound for the s-box [s0, s1] (s0 = None: the box w' in [0, e^SMIN])"""
    s0, s1 = args
    if ORDER == 2 and s0 is not None:
        return sbox2(args)
    n, M, W = _G["n"], _G["M"], _G["W"]
    z1 = IV.point(np.zeros(1))
    if s0 is None:
        wb = IV(np.zeros(1), rig.exp_iv([SMIN]).hi); w3b = IV(np.zeros(1), rig.exp_iv([SMIN], Fr(1, 3)).hi)
        w, w3 = Dual(wb, (z1, z1)), Dual(w3b, (z1, z1))
        wm, w3m, ds = wb, w3b, 0.0
        hmin = W.FL
        sa, sb = -np.inf, SMIN
    else:
        e0, e1 = rig.exp_iv([s0]), rig.exp_iv([s1]); t0, t1 = rig.exp_iv([s0], Fr(1, 3)), rig.exp_iv([s1], Fr(1, 3))
        wb = IV(e0.lo, e1.hi); w3b = IV(t0.lo, t1.hi)
        w, w3 = Dual(wb, (wb, z1)), Dual(w3b, (w3b * IV.const(Fr(1, 3)), z1))
        sm = (s0 + s1) / 2; wm, w3m = rig.exp_iv([sm]), rig.exp_iv([sm], Fr(1, 3)); ds = s1 - s0
        hmin = W.ext(np.array([s0]), np.array([s1]), np.minimum)[0]
        sa, sb = s0, s1
    if s0 is None:
        dwb = dfun(M, w, w3); dwm = dfun(M, wm, w3m)
    else:
        p0, p1 = rig.exp_iv([-s1]), rig.exp_iv([-s0]); Pb = IV(p0.lo, p1.hi)
        Pd, Wd = Dual(Pb, (-Pb, z1)), Dual(wb, (wb, z1))
        Pm = rig.exp_iv([-sm])
        dwb = dfun2(M, Pd, Wd); dwm = dfun2(M, Pm, wm)
        MU = _G["MU"]
        if MU is not None:                 # d(w) = d0(w) m(s)
            mv, msl = MU.box(np.array([s0]), np.array([s1]))
            dwb = dwb * Dual(mv + 1, (msl, z1)); dwm = dwm * (MU.point(np.array([sm])) + 1)
    total = 0.0; worst_u = None
    for sd in (far_sides() if s0 is None else _G["sides"]):
        if s0 is None:
            Rb = Rfun(M, n, sd, w, w3, dwb, sd.E, sd.Ei, sd.Eh, sd.E3i, sd.k, sd.sign)
            Rm = Rfun(M, n, sd, wm, w3m, dwm, sd.Em, sd.Eim, sd.Ehm, sd.E3im, sd.km, sd.sign)
        else:
            reg = "P" if s0 >= 0 else "w"
            mtb = mtm = None
            if _G["MU"] is not None:       # d(w e^{-u}) = d0 m(s - u)
                tv, tsl = _G["MU"].box(s0 - sd.u1, s1 - sd.u0)
                mtb = Dual(tv + 1, (tsl, -tsl)); mtm = _G["MU"].point(sm - sd.um) + 1
            Rb = Rfun2(M, n, Pd, Wd, sd.E, sd.Eh, dwb, sd.k, sd.sign, reg, mtb)
            Rm = Rfun2(M, n, Pm, wm, sd.Em, sd.Ehm, dwm, sd.km, sd.sign, reg, mtm)
        for V in (_G["VS"] if s0 is not None else []):   # rank-one comparison terms v_i(s) v_i(s-u)  (v_i = 0 for |s| >= 20)
            vv, vsl = V.box(np.array([s0]), np.array([s1]))
            tv, tsl = V.box(s0 - sd.u1, s1 - sd.u0)
            Rb = Rb - Dual(vv, (vsl, z1)) * Dual(tv, (tsl, -tsl))
            Rm = Rm - V.point(np.array([sm])) * V.point(sm - sd.um)
        enc = Rm + Rb.g[0] * IV(-ds / 2 * np.ones(sd.K), ds / 2 * np.ones(sd.K)) + Rb.g[1] * IV(-sd.du / 2, sd.du / 2)
        sup = enc.absmax()
        if _G.get("diag"):
            _G.setdefault("diag_out", []).append(dict(sign=sd.sign, um=sd.um.copy(), du=sd.du.copy(), mid=Rm.absmax(),
                                                      gs=Rb.g[0].absmax() * ds / 2, gu=Rb.g[1].absmax() * sd.du / 2))
        if not np.all(np.isfinite(sup)):
            return (s0, s1, float("inf"), float(dwb.v.hi[0]))
        lo = np.where(np.isfinite(sa), sa - sd.u1, -np.inf) if s0 is not None else np.full(sd.K, -1e9)
        hi = sb - sd.u0
        hmax = W.ext(np.maximum(lo, -1e9), hi, np.maximum)
        total += float(np.sum(sd.du * sup * hmax))
    total = total / hmin * (1 + 1e-9)
    return (s0, s1, total, float(dwb.v.hi[0]))


def s_inputs2(s0, s1):
    """second-order s-inputs on the s-box [s0, s1]: HDual over the box and Dual at its midpoint of P = e^{-s}
    (P' = -P, P'' = P), w' = e^s and d(w') (with the multiplier m(s); dyadic s-boxes contain no node of m)"""
    M = _G["M"]
    s0 = np.atleast_1d(np.asarray(s0, float)); s1 = np.atleast_1d(np.asarray(s1, float))   # one or several s-boxes
    z1 = IV.point(np.zeros(len(s0))); Z = {(0, 0): z1, (0, 1): z1, (1, 1): z1}
    e0, e1 = rig.exp_iv(s0), rig.exp_iv(s1); wb = IV(e0.lo, e1.hi)
    sm = (s0 + s1) / 2; wm = rig.exp_iv(sm)
    p0, p1 = rig.exp_iv(-s1), rig.exp_iv(-s0); Pb = IV(p0.lo, p1.hi); Pm = rig.exp_iv(-sm)
    Pd = HDual(Pb, (-Pb, z1), {(0, 0): Pb, (0, 1): z1, (1, 1): z1})
    Wd = HDual(wb, (wb, z1), {(0, 0): wb, (0, 1): z1, (1, 1): z1})
    Pm1 = Dual(Pm, (-Pm, z1)); Wm1 = Dual(wm, (wm, z1))
    dwb = dfun2(M, Pd, Wd); dwm = dfun2(M, Pm1, Wm1)
    MU = _G["MU"]
    if MU is not None:
        mv, msl, msm = MU.box2(s0, s1); assert msm.all()
        dwb = dwb * HDual(mv + 1, (msl, z1), Z); dwm = dwm * Dual(MU.point(sm) + 1, (msl, z1))
    vs = []
    for V in _G["VS"]:
        vv, vsl, vsm = V.box2(s0, s1); assert vsm.all()
        vs.append((HDual(vv, (vsl, z1), Z), Dual(V.point(sm), (vsl, z1))))
    return dict(K=len(s0), s0=s0, s1=s1, sm=sm, ds=s1 - s0, Pd=Pd, Wd=Wd, Pm1=Pm1, Wm1=Wm1, dwb=dwb, dwm=dwm, vs=vs)


def take_s(S, idx):
    """the s-inputs S (s_inputs2 over several s-boxes) at the indices idx"""
    K = S["K"]; out = dict(K=len(idx))
    for key in ("s0", "s1", "sm", "ds"): out[key] = S[key][idx]
    for key in ("Pd", "Wd", "Pm1", "Wm1", "dwb", "dwm"): out[key] = rig.take(S[key], idx, K)
    out["vs"] = [(rig.take(vb, idx, K), rig.take(vm, idx, K)) for vb, vm in S["vs"]]
    return out


def take_u(U, idx):
    """the u-inputs U (u_inputs2) at the indices idx"""
    K = U["K"]; out = dict(sign=U["sign"], K=len(idx))
    for key in ("u0", "u1", "um", "du"): out[key] = U[key][idx]
    for key in ("E2", "Em1", "Eh2", "Ehm1", "k2", "km1"): out[key] = rig.take(U[key], idx, K)
    return out


def cell_bounds2(S, U):
    """for the s-box S (s_inputs2) and the u-boxes U (u_inputs2, one side): per u-box an upper bound of
    sup_{s in S} int_{u-box} |R(s,u)| du, the minimum of the first-order bound du sup|R(m) + G.(x - m)| and the
    second-order bound (B1'), together with the weight bound hmax over the box and the main part du C"""
    n, M, W = _G["n"], _G["M"], _G["W"]
    s0, s1, sm, ds = S["s0"], S["s1"], S["sm"], S["ds"]          # arrays: length 1 or one entry per u-box
    K = U["K"]; zK = IV.point(np.zeros(K)); ZK = {(0, 0): zK, (0, 1): zK, (1, 1): zK}
    u0, u1, um, du = U["u0"], U["u1"], U["um"], U["du"]
    assert np.min(s0) >= 0 or np.max(s1) <= 0                   # dyadic s-boxes never straddle s = 0
    reg = "P" if np.min(s0) >= 0 else "w"
    smooth = np.ones(K, bool)
    mtb = mtm = None
    MU = _G["MU"]
    if MU is not None:                     # d(w e^{-u}) = d0 m(s - u)
        tv, tsl, tsm = MU.box2(s0 - u1, s1 - u0); smooth &= tsm
        mtb = HDual(tv + 1, (tsl, -tsl), ZK); mtm = Dual(MU.point(sm - um) + 1, (tsl, -tsl))
    Rb = Rfun2(M, n, S["Pd"], S["Wd"], U["E2"], U["Eh2"], S["dwb"], U["k2"], U["sign"], reg, mtb)
    Rm = Rfun2(M, n, S["Pm1"], S["Wm1"], U["Em1"], U["Ehm1"], S["dwm"], U["km1"], U["sign"], reg, mtm)
    for V, (vb, vm) in zip(_G["VS"], S["vs"]):   # rank-one comparison terms v_i(s) v_i(s-u)
        tv, tsl, tsm = V.box2(s0 - u1, s1 - u0); smooth &= tsm
        Rb = Rb - vb * HDual(tv, (tsl, -tsl), ZK)
        Rm = Rm - vm * Dual(V.point(sm - um), (tsl, -tsl))
    hd = du / 2
    enc = Rm.v + Rb.g[0] * IV(-ds / 2 * np.ones(K), ds / 2 * np.ones(K)) + Rb.g[1] * IV(-hd, hd)
    B1 = du * enc.absmax()                                       # first-order mean-value bound
    C = Rm.v.absmax() + Rm.g[0].absmax() * (ds / 2)              # max |R(m) + R_s(m)(s - s_m)| over the s-box
    g = Rm.g[1].absmax()
    lin = np.where(C >= g * hd, du * C, (C * C + g * g * hd * hd) / np.where(g > 0, g, 1.0))
    Hss, Hsu, Huu = (Rb.h[p].absmax() for p in ((0, 0), (0, 1), (1, 1)))
    quad = du * Hss * (ds * ds / 8) + Hsu * (ds / 2) * (du * du / 4) + Huu * (du * du * du / 24)
    B2 = np.where(smooth, (lin + quad) * (1 + 1e-12), np.inf)
    bound = np.minimum(B1, B2)
    hmax = W.ext(s0 - u1, s1 - u0, np.maximum)
    info = dict(main=du * C, B1=B1, B2=B2, smooth=smooth)
    if _G.get("diag"):
        mid = lambda x: (x.lo + x.hi) / 2
        info.update(Rv=mid(Rm.v), Rs=mid(Rm.g[0]), Ru=mid(Rm.g[1]), Hss=Hss, Hsu=Hsu, Huu=Huu,
                    RvA=Rm.v.absmax(), RsA=Rm.g[0].absmax(), RuA=Rm.g[1].absmax())
    return bound, hmax, info


REF_U = int(os.environ.get("BMV_REFU", 4))       # refinement: u-boxes split into REF_U parts ...
REF_S = int(os.environ.get("BMV_REFS", 8))       # ... and the s-box into REF_S parts (dyadic)
REF_TOL = float(os.environ.get("BMV_REFTOL", 1e-5))   # refine a u-box when its excess over the main part, times hmax/hmin, exceeds this
REF_DEPTH = int(os.environ.get("BMV_REFDEPTH", 2))
REF_RATIO = float(os.environ.get("BMV_REFRATIO", 0.25))   # ... and its excess is at least this fraction of its main part


def refine2(S, U, sel, hmin, depth):
    """refined bound of sup_{s in S} int_{u-box i} |R| h du for the u-boxes sel of U: the s-box is split into REF_S
    dyadic parts and each u-box into REF_U; per u-box, max over the s-parts of the sum over its u-parts (each part
    bounded by cell_bounds2, recursively refined where still loose)"""
    cfg = _G["cfg"]
    a = U["u0"][sel]; b = U["u1"][sel]
    tt = np.arange(REF_U + 1) / REF_U
    nodes = a[:, None] + (b - a)[:, None] * tt[None, :]           # dyadic: exact in float64
    Usub = u_inputs2(_G["n"], U["sign"], cfg["ETA"], cfg["LAM"], _G["M"], nodes[:, :-1].ravel(), nodes[:, 1:].ravel())
    best = np.zeros(len(sel))
    s0, s1 = S["s0"], S["s1"]
    for j in range(REF_S):
        Sj = s_inputs2(s0 + (s1 - s0) * j / REF_S, s0 + (s1 - s0) * (j + 1) / REF_S)
        bound, hmax, info = cell_bounds2(Sj, Usub)
        contrib = bound * hmax
        if depth > 1:
            exc = (contrib - info["main"] * hmax) / hmin
            sub = np.nonzero((exc > REF_TOL / (REF_S * REF_U)) & (exc > REF_RATIO * info["main"] * hmax / hmin))[0]
            if len(sub):
                contrib[sub] = np.minimum(contrib[sub], refine2(Sj, Usub, sub, hmin, depth - 1))
        best = np.maximum(best, contrib.reshape(len(sel), REF_U).sum(axis=1))
    return best


def refine2v(S, Uf, sel):
    """depth-1 refinement in one vectorised evaluation: for each selected u-box (index into the base boxes; its REF_U
    children are Uf[i*REF_U + r]) and each of the REF_S dyadic s-parts of the s-box S, the bound of every cell; per
    u-box the maximum over the s-parts of the sum over its children (sup_s sum <= sum sup_s, sup of a union = max)"""
    s0, s1 = float(S["s0"][0]), float(S["s1"][0])
    L = len(sel)
    child = (sel[:, None] * REF_U + np.arange(REF_U)[None, :]).ravel()
    jj = np.arange(REF_S)
    Sp = s_inputs2(s0 + (s1 - s0) * jj / REF_S, s0 + (s1 - s0) * (jj + 1) / REF_S)
    Sc = take_s(Sp, np.repeat(jj, L * REF_U))
    Uc = take_u(Uf, np.tile(child, REF_S))
    bound, hmax, info = cell_bounds2(Sc, Uc)
    return (bound * hmax).reshape(REF_S, L, REF_U).sum(axis=2).max(axis=0)


def sbox2(args):
    """weighted row bound for the regular s-box [s0, s1] with min(first-order, second-order) box bounds (B1') and
    adaptive refinement of the loosest boxes"""
    s0, s1 = args
    W = _G["W"]
    hmin = W.ext(np.array([s0]), np.array([s1]), np.minimum)[0]
    S = s_inputs2(s0, s1)
    total = 0.0; nref = 0
    for sd in _G["sides"]:
        bound, hmax, info = cell_bounds2(S, sd.U2)
        contrib = bound * hmax
        exc = (contrib - info["main"] * hmax) / hmin
        sel = np.nonzero((exc > REF_TOL) & (exc > REF_RATIO * info["main"] * hmax / hmin))[0]
        if len(sel) and REF_DEPTH == 1:
            contrib[sel] = np.minimum(contrib[sel], refine2v(S, sd.U2f, sel))
            nref += len(sel)
        elif len(sel) and REF_DEPTH > 1:
            contrib[sel] = np.minimum(contrib[sel], refine2(S, sd.U2, sel, hmin, REF_DEPTH))
            nref += len(sel)
        if _G.get("diag"):
            info.update(sign=sd.sign, um=sd.um.copy(), du=sd.du.copy(), contrib=contrib / hmin, sel=sel)
            _G.setdefault("diag_out", []).append(info)
        if not np.all(np.isfinite(contrib)):
            return (s0, s1, float("inf"), float(S["dwb"].v.hi[0]))
        total += float(np.sum(contrib))
    _G["nref"] = nref
    total = total / hmin * (1 + 1e-9)
    return (s0, s1, total, float(S["dwb"].v.hi[0]))


def sbox_safe(args):
    """sbox; an exception (an enclosure that cannot be evaluated) only marks this s-box as not certified (bound inf,
    printed to the log) instead of discarding the whole run.  inf can only make the final check fail, never pass."""
    try:
        return sbox(args)
    except Exception as e:
        print(f"  s-box [{args[0]}, {args[1]}]: {type(e).__name__}: {e} -> bound inf (not certified)", flush=True)
        return (args[0], args[1], float("inf"), float("inf"))


if __name__ == "__main__":
    t0 = time.time(); n = N; procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    cfg = load_cfg(n)
    print(f"PART (B_{n}): ETA = {cfg['ETA']}, LAM = {cfg['LAM']}, weight floor {cfg['FLOOR']}, nodes {cfg['S0']}:{cfg['DS']}:{cfg['S1']}, " +
          (f"rank-one terms: {len(cfg['vs'])}" if 'vs' in cfg else f"rank-one term: {'yes' if 'v' in cfg else 'no'}") + f", multiplier m: {'yes' if 'm' in cfg else 'no'}, grid {GRID}" + ("" if GRID.startswith("fine") else f" (u-box 1/{UF}, s-box 1/{SF})") + (f", second-order box bounds (BMV_ORDER=2; refinement u x{REF_U}, s x{REF_S}, tol {REF_TOL}, ratio {REF_RATIO}, depth {REF_DEPTH})" if ORDER == 2 else "") + (f", third series (beta <= 1/2, r0 = 3/4, N1 = 2n+{rig.SERIES3_N1})" if rig.SERIES3 else ""), flush=True)
    sn = s_nodes(); boxes = [(None, None)] + list(zip(sn[:-1], sn[1:]))
    # the box w' < e^SMIN omits the rank-one terms v_i(s) v_i(s-u) and the multiplier factors 1 + m(s), 1 + m(s-u);
    # valid because v_i(s) = 0 and m(s) = 0 for s <= SMIN, and m(s - u) = 0 for s - u <= SMIN + U:
    for t in (cfg["vs"] if "vs" in cfg else [cfg["v"]] if "v" in cfg else []):
        assert t["x0"] >= SMIN and t["ys"][0] == 0
    if "m" in cfg:
        nz = np.nonzero(np.asarray(cfg["m"]["ys"], float))[0]
        assert len(nz) == 0 or cfg["m"]["x0"] + (nz[0] - 1) * cfg["m"]["dx"] >= SMIN + U, "multiplier support reaches s - u <= SMIN + U"
    if RESCALE:
        print("(B1) scale factor c^(n-4)/(x1 x2)^((n-3)/2) evaluated as x_c^((n-5)/2)/x_o^((n-3)/2) "
              "(BMV_RESCALE=1: no double-precision overflow)", flush=True)
    smin_note = f" (regular from SMIN = {SMIN})" if SMIN != -60 else ""
    print(f"(B1) {len(boxes)} s-boxes on [-inf, {SMAX}]{smin_note}, {2 * (len(u_nodes()) - 1)} u-boxes on [-{U},{U}]"
          + (f" ({FAR_F}-fold on the box w' < e^SMIN)" if FAR_F > 1 else ""), flush=True)
    if len(sys.argv) > 3 and sys.argv[3] == "final":
        res = [tuple(r) for r in json.load(open(f"partB_n{n}{TAG}_B1.json"))["res"]]
        assert len(res) == len(boxes) and all((r[0], r[1]) == (b[0], b[1]) for r, b in zip(res, boxes))
        print(f"(B1) loaded {len(res)} certified s-box results from partB_n{n}{TAG}_B1.json", flush=True)
    else:
        with Pool(procs, initializer=_init, initargs=(n,)) as pool:
            res = pool.map(sbox_safe, boxes, chunksize=4)
    worst = max(res, key=lambda r: r[2]); Dmax_box = max(r[3] for r in res)
    print(f"(B1) max weighted row bound over s-boxes: {worst[2]:.5f} (s-box [{worst[0]},{worst[1]}])   ({time.time()-t0:.0f}s)", flush=True)
    for q in (-20, -5, -2, -1, 0, 1, 2, 5, 20):
        r = min((r for r in res if r[0] is not None), key=lambda r: abs(r[0] - q)); print(f"     s ~ {q:+d}: {r[2]:.4f}")
    if not (len(sys.argv) > 3 and sys.argv[3] == "final"):
        json.dump(dict(res=[(r[0], r[1], r[2], r[3]) for r in res]), open(f"partB_n{n}{TAG}_B1.json", "w"))
    import os
    if not os.path.exists(f"consts_n{n}.json"):
        print(f"consts_n{n}.json (part C) missing: B2/B3 not evaluated"); sys.exit(1)
    consts = json.load(open(f"consts_n{n}.json"))
    # ---- constants (rigorous, Arb) ----
    flint.ctx.prec = 80
    _init(n); M = _G["M"]; W = _G["W"]
    Mb = arb(Fr(consts["M"]).numerator) / Fr(consts["M"]).denominator
    cmin = arb(Fr(consts["c_min"]).numerator) / Fr(consts["c_min"]).denominator
    cn_lo = arb(float(M.cn.lo[0])); kap0_lo = arb(float(M.kap0.lo[0])); cn_hi = arb(float(M.cn.hi[0]))
    ETA, LAM = cfg["ETA"], cfg["LAM"]
    eta = arb(ETA.numerator) / ETA.denominator; lam = arb(LAM.numerator) / LAM.denominator
    hratio = arb(float(W.vals.max())) / arb(float(W.FL))
    W0 = arb(SMAX).exp(); Ua = arb(U)
    # Dmax: boxes for v <= e^SMAX, analytic bound beyond:  d(v)^2 <= M c_n / (kappa0 c_min (v+1))
    Dmax2 = max(arb(Dmax_box) ** 2, Mb * cn_hi / (kap0_lo * cmin * W0))
    # int |kappa| over R: boxes + tails  (|kappa(u)| <= M e^{-n|u|/6})
    intkap = sum(float(np.sum(sd.du * np.maximum(np.abs(sd.kap.v.lo), np.abs(sd.kap.v.hi)))) for sd in _G["sides"])
    intkap = arb(intkap) * (1 + arb(1e-9)) + 2 * Mb * 6 / n * (-(n * Ua) / 6).exp()
    intk = (intkap + 2 * eta / lam) / cn_lo
    # (B2) tails |u| > U for every row s <= SMAX
    Phi_tail = Mb / cmin * ((W0 + 1) ** (arb(n - 3) / 6) * arb(6) / n * (-(n * Ua) / 6).exp() + 2 * (-Ua / 2).exp())
    k_tail = 2 * (Mb * 6 / n * (-(n * Ua) / 6).exp() + eta / lam * (-lam * Ua).exp()) / cn_lo
    tails = hratio * (Phi_tail + Dmax2 * k_tail)
    print(f"(B2) tails |u|>{U}: <= {tails.upper()}   (M = {consts['M']}, c_min = {consts['c_min']}, Dmax^2 <= {Dmax2.upper()}, int k <= {intk.upper()})", flush=True)
    # (B3) w' >= e^SMAX
    from flint import arb as A_
    Bfun = (arb(1) / 2).gamma() * (arb(n) / 6).gamma() / (arb(1) / 2 + arb(n) / 6).gamma()
    intPhi = Mb / cmin * (2 / (W0 + 1) + (1 + 1 / W0) ** (arb(n - 3) / 6) * W0 ** (-arb(1) / 2) * Bfun)
    dW = (Mb * cn_hi / (kap0_lo * cmin * W0)).sqrt()
    B3 = hratio * (intPhi + dW * Dmax2.sqrt() * intk)
    print(f"(B3) w' >= e^{SMAX}: B_h <= {B3.upper()}", flush=True)
    total = max(arb(worst[2]) + tails, B3)
    ok = total.upper() < 1
    print(f"RESULT (n={n}): sup_s B_h(s) <= {float(total.upper()):.5f}", "< 1  =>  PART (B) VERIFIED" if ok else ">= 1  => FAILED",
          f"({time.time()-t0:.0f}s)")
