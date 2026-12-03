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
 (B2) tails |u| > U, from |F2hat(alpha,beta)| <= M beta^{2(n-3)} and rho1hat >= c_min (consts_n{n}.json, part C);
 (B3) w' >= e^SMAX, from the same bounds.
usage: python partB_n.py n [procs]"""
import sys, time, json, math, numpy as np
from fractions import Fraction as Fr
from multiprocessing import Pool
import flint
from flint import arb
from ivec import IV
from dualiv import Dual
import rig

N = int(sys.argv[1]) if __name__ == "__main__" else None
import os as _os
SMIN = -60
SMAX = int(_os.environ.get("BMV_SMAX", 40))   # rows with w' > e^SMAX are handled by the far-field bound (B3)
U = int(_os.environ.get("BMV_U", 40))         # |u| > U is handled by the tail bound (B2)


import os
UF = int(os.environ.get("BMV_UF", 256))   # u-boxes of width 1/UF on [-8,8] (1/32 beyond)
SF = int(os.environ.get("BMV_SF", 128))   # s-boxes of width 1/SF on [-16,16] (1/8 beyond)


GRID = os.environ.get("BMV_GRID", "standard")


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
    def __init__(self, n, sign, ETA, LAM, M):
        nodes = u_nodes(); a, b = nodes[:-1], nodes[1:]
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


def dfun(M, v, v3):
    """d(v) for v (and v3 = v^{1/3}) in IV or Dual arithmetic"""
    from dualiv import cbrt
    al = v3 / cbrt(v + 1)
    q = M.F2hat_b1(al) / ((v + 1) * M.rho1hat(al)) * (M.cn / M.kap0)
    return q.sqrt()


def Rfun(M, n, sd, w, w3, dw, E, Ei, Eh, E3i, k, sign):
    """R on one side; w, w3 = w^{1/3}: IV or Dual; dw = d(w); E = e^u, Ei = e^{-u}, Eh = e^{u/2}, E3i = e^{-u/3}"""
    from dualiv import cbrt
    if sign > 0: b = w + 1; c = w + E
    else: b = w + E; c = w + 1
    c3 = cbrt(c)
    al = w3 / c3; be = cbrt(b) / c3
    F2 = rig.F2hat_auto(M, al, be)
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


def sbox(args):
    """weighted row bound for the s-box [s0, s1] (s0 = None: the box w' in [0, e^SMIN])"""
    s0, s1 = args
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
    for sd in _G["sides"]:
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


if __name__ == "__main__":
    t0 = time.time(); n = N; procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    cfg = load_cfg(n)
    print(f"PART (B_{n}): ETA = {cfg['ETA']}, LAM = {cfg['LAM']}, weight floor {cfg['FLOOR']}, nodes {cfg['S0']}:{cfg['DS']}:{cfg['S1']}, " +
          (f"rank-one terms: {len(cfg['vs'])}" if 'vs' in cfg else f"rank-one term: {'yes' if 'v' in cfg else 'no'}") + f", multiplier m: {'yes' if 'm' in cfg else 'no'}, grid {GRID}" + ("" if GRID.startswith("fine") else f" (u-box 1/{UF}, s-box 1/{SF})"), flush=True)
    sn = s_nodes(); boxes = [(None, None)] + list(zip(sn[:-1], sn[1:]))
    print(f"(B1) {len(boxes)} s-boxes on [-inf, {SMAX}], {2 * (len(u_nodes()) - 1)} u-boxes on [-{U},{U}]", flush=True)
    if len(sys.argv) > 3 and sys.argv[3] == "final":
        res = [tuple(r) for r in json.load(open(f"partB_n{n}_B1.json"))["res"]]
        assert len(res) == len(boxes) and all((r[0], r[1]) == (b[0], b[1]) for r, b in zip(res, boxes))
        print(f"(B1) loaded {len(res)} certified s-box results from partB_n{n}_B1.json", flush=True)
    else:
        with Pool(procs, initializer=_init, initargs=(n,)) as pool:
            res = pool.map(sbox, boxes, chunksize=4)
    worst = max(res, key=lambda r: r[2]); Dmax_box = max(r[3] for r in res)
    print(f"(B1) max weighted row bound over s-boxes: {worst[2]:.5f} (s-box [{worst[0]},{worst[1]}])   ({time.time()-t0:.0f}s)", flush=True)
    for q in (-20, -5, -2, -1, 0, 1, 2, 5, 20):
        r = min((r for r in res if r[0] is not None), key=lambda r: abs(r[0] - q)); print(f"     s ~ {q:+d}: {r[2]:.4f}")
    if not (len(sys.argv) > 3 and sys.argv[3] == "final"):
        json.dump(dict(res=[(r[0], r[1], r[2], r[3]) for r in res]), open(f"partB_n{n}_B1.json", "w"))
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
