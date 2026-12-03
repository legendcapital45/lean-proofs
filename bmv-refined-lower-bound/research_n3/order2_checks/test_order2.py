"""Checks of the second-order Part B mode (BMV_ORDER=2):
 1. HDual gradient == Dual gradient at thin points; HDual Hessian ~ finite differences of the Dual gradient;
 2. containment: R at random points of each box lies in R(m) + grad R(m).(x-m) +- 1/2 |H| |x-m|^2 bounds;
 3. row bounds: order 2 <= order 1 (same grid)."""
import os, sys, time, numpy as np
sys.path.insert(0, os.getcwd())
os.environ["BMV_ORDER"] = "2"
import partB_n as PB, rig
from fractions import Fraction as Fr
from ivec import IV
from dualiv import Dual
from hdualiv import HDual
n = int(sys.argv[1]); s0 = float(sys.argv[2]); ds = float(sys.argv[3]) if len(sys.argv) > 3 else 1 / 512
PB._init(n); M = PB._G["M"]; cfg = PB._G["cfg"]; ETA, LAM = cfg["ETA"], cfg["LAM"]
MU = PB._G["MU"]; VS = PB._G["VS"]
rng = np.random.default_rng(1)

def R_at(s, u, sign, kind="iv"):
    """R(s,u) at points (arrays), as IV (kind 'iv'), Dual ('dual', variables s,u) or HDual ('hdual')"""
    K = len(s); z = IV.point(np.zeros(K))
    ex = lambda x, c: rig.exp_iv(x, c)
    P, Wv, E, Eh = ex(-s, 1), ex(s, 1), ex(u, 1), ex(u, Fr(1, 2))
    Ab, Eps = ex(u, Fr(-sign, 3)), ex(u, -sign * LAM)
    Pk = ex(u, Fr(sign * (n - 4), 2))
    c = lambda q: IV.const(Fr(q))
    if kind == "iv":
        mk = lambda v, ds_, du_, hss, hsu, huu: v
    elif kind == "dual":
        mk = lambda v, ds_, du_, hss, hsu, huu: Dual(v, (ds_, du_))
    else:
        mk = lambda v, ds_, du_, hss, hsu, huu: HDual(v, (ds_, du_), {(0, 0): hss, (0, 1): hsu, (1, 1): huu})
    P_ = mk(P, -P, z, P, z, z); W_ = mk(Wv, Wv, z, Wv, z, z)
    E_ = mk(E, z, E, z, z, E); Eh_ = mk(Eh, z, Eh * c(Fr(1, 2)), z, z, Eh * c(Fr(1, 4)))
    q = Fr(-sign, 3); Ab_ = mk(Ab, z, Ab * c(q), z, z, Ab * c(q * q))
    q = -sign * LAM; Eps_ = mk(Eps, z, Eps * c(q), z, z, Eps * c(q * q))
    q = Fr(sign * (n - 4), 2); Pk_ = mk(Pk, z, Pk * c(q), z, z, Pk * c(q * q))
    kap = rig.F2hat_auto(M, None, Ab_, alpha_zero=True) * Pk_
    k = (kap + Eps_ * IV.const(ETA)) / M.cn
    dw = PB.dfun2(M, P_, W_)
    mt = None
    if MU is not None:
        mv = MU.point(s); msl = MU.box2(s, s)[1]
        dw = dw * mk(mv + 1, msl, z, z, z, z)
        tv = MU.point(s - u); tsl = MU.box2(s - u, s - u)[1]
        mt = mk(tv + 1, tsl, -tsl, z, z, z)
    reg = "P" if s[0] >= 0 else "w"
    R = PB.Rfun2(M, n, P_, W_, E_, Eh_, dw, k, sign, reg, mt)
    for V in VS:
        vv = V.point(s); vsl = V.box2(s, s)[1]; tv = V.point(s - u); tsl = V.box2(s - u, s - u)[1]
        R = R - mk(vv, vsl, z, z, z, z) * mk(tv, tsl, -tsl, z, z, z)
    return R

# 1. derivatives at thin points
sign = +1
s = np.full(6, s0 + 0.3 * ds); u = np.array([0.4, 1.7, 3.1, 3.2, 6.5, 15.0])
Rd = R_at(s, u, sign, "dual"); Rh = R_at(s, u, sign, "hdual")
for k in range(2):
    a = Rd.g[k]; b = Rh.g[k]
    print(f"grad[{k}] dual vs hdual (mid): max rel diff {np.max(np.abs((a.lo+a.hi)-(b.lo+b.hi))/np.maximum(1e-300, np.abs(a.lo+a.hi))):.2e}")
eps = 1e-5
for (i, j) in ((0, 0), (0, 1), (1, 1)):
    sp = s + (eps if j == 0 else 0); up = u + (eps if j == 1 else 0)
    sm_ = s - (eps if j == 0 else 0); um_ = u - (eps if j == 1 else 0)
    gp = R_at(sp, up, sign, "dual").g[i]; gm = R_at(sm_, um_, sign, "dual").g[i]
    fd = ((gp.lo + gp.hi) - (gm.lo + gm.hi)) / 2 / (2 * eps)
    h = Rh.h[(i, j)]; hm = (h.lo + h.hi) / 2
    print(f"H{(i,j)}: hdual {np.array2string(hm, precision=4)}  fd {np.array2string(fd, precision=4)}")

s1 = s0 + ds
_G = PB._G; _G["diag"] = True; _G.pop("diag_out", None)
t = time.time(); r2 = PB.sbox2((s0, s1)); t2 = time.time() - t
out = [d for d in _G["diag_out"] if d["sign"] == sign][0]
_G["diag"] = False
os.environ["BMV_ORDER"] = "1"; PB.ORDER = 1
t = time.time(); r1 = PB.sbox((s0, s1)); t1 = time.time() - t
print(f"row [{s0}, {s1}]: order 1 {r1[2]:.5f} ({t1:.1f}s), order 2 {r2[2]:.5f} ({t2:.1f}s); smooth boxes {out['smooth'].mean():.3f}")
B1, B2 = out["B1"], out["B2"]
print(f"   sum B1 {np.sum(B1):.4g}, sum min(B1,B2) {np.sum(np.minimum(B1,B2)):.4g}; boxes where B2 < B1: {np.mean(B2 < B1):.3f}")

# 2. containment: R at random points of every box in the second-order form (smooth boxes)
s1 = s0 + ds; smid = (s0 + s1) / 2
bad = 0; worst = 0.0; checked = 0
idx = np.nonzero(out["smooth"])[0]
pick = np.unique(np.concatenate([idx[np.searchsorted(out["um"][idx], [0.1, 1.0, 2.9, 3.14, 3.16, 3.5, 5.0, 9.0, 15.0]).clip(0, len(idx) - 1)],
                                 rng.choice(idx, 60, replace=False)]))
for i in pick:
    um, du = out["um"][i], out["du"][i]
    ss = rng.uniform(s0, s1, 64); uu = rng.uniform(um - du / 2, um + du / 2, 64)
    v = R_at(ss, uu, sign, "iv"); vm = (v.lo + v.hi) / 2
    dsg, dug = ss - smid, uu - um
    lin = out["Rv"][i] + out["Rs"][i] * dsg + out["Ru"][i] * dug
    rem = 0.5 * (out["Hss"][i] * dsg ** 2 + 2 * out["Hsu"][i] * np.abs(dsg * dug) + out["Huu"][i] * dug ** 2)
    excess = np.abs(vm - lin) - rem
    tol = 1e-9 * (np.abs(vm) + np.abs(lin)) + 1e-12
    bad += int(np.sum(excess > tol)); worst = max(worst, float(np.max(excess / np.maximum(rem, 1e-300)))); checked += len(ss)
print(f"containment: {checked} random points in {len(pick)} boxes, violations {bad}; max (|R - lin| - rem)/rem = {worst:.3g}")
