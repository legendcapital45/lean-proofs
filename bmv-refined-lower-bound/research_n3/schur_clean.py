"""Float (non-rigorous) design estimate of the two inequalities of the (n,3) proof, evaluated through the
cancellation-free clean forms (cleaneval.py):
  (A_n)  kappa_hat(xi) + eps_hat(xi) >= 0,   eps(u) = eta e^{-lam|u|}
  (B_n)  sup_{w'} B(w') < 1,  B(w') = int |Phi(w',u) - d(w') d(w' e^{-u}) k(u)| du,  k = (kappa + eps)/c_n
usage: python schur_clean.py n eta lam"""
import sys, time, numpy as np
import cleaneval as CE

def ucut(n):
    """|u| beyond which float64 values are dominated by the amplification e^{(n-4)|u|/2} of rounding errors; the
    true kernel there is below M e^{-n|u|/6}, so the design ignores it (the rigorous parts bound these tails)"""
    return 40.0 if n <= 4 else min(40.0, 2 * 18.0 / (n - 4))


def setup(n, use_series=True):
    m = CE.model(n); UC = ucut(n)
    if use_series and n >= 5:
        import series_n
        SS = series_n.Series(n, N1=2 * n + 64, beta0=series_n.Fr(7, 20), r0=series_n.Fr(3, 5))
        UC = 40.0
        def F2h(al, be):
            al = np.asarray(al, float); be = np.asarray(be, float)
            out = np.asarray(CE.F2hat_fl(m, al, be), float) * np.ones(np.broadcast(al, be).shape)
            small = be <= 0.35
            if np.any(small):
                ab = np.broadcast_to(al, out.shape)[small]; bb = np.broadcast_to(be, out.shape)[small]
                out[small] = SS.poly_float(ab, bb)
            return out
    else:
        F2h = lambda al, be: CE.F2hat_fl(m, al, be)
    rh = lambda t: m["rho"].fl(t)
    cn = float(rh(np.array([0.0]))[0])
    def F2(a, b, c):                       # a <= b <= c
        return c ** (n - 4) * F2h(np.cbrt(a / c), np.cbrt(b / c))
    def rho1(a, x): return x ** (n - 3) * rh(np.cbrt(a / x))
    def kappa(u):
        u = np.abs(np.asarray(u, float))
        return np.where(u <= UC, np.exp((n - 4) * np.minimum(u, UC) / 2) * F2h(np.zeros_like(u), np.exp(-np.minimum(u, UC) / 3)), 0.0)
    K0 = float(kappa(np.array([0.0]))[0])
    def Phi(w, u):
        u = np.asarray(u, float); e = np.exp(u)
        b = w + np.minimum(1.0, e); c = w + np.maximum(1.0, e)
        val = F2(w + 0 * u, b, c) * np.exp(u / 2) / np.sqrt(rho1(w + 0 * u, w + 1.0) * rho1(w + 0 * u, w + e))
        return np.where(np.abs(u) <= UC, val, 0.0)
    def d(v):
        v = np.asarray(v, float); al = np.cbrt(v / (v + 1.0))
        return np.sqrt(F2h(al, np.ones_like(al)) / ((v + 1.0) * rh(al)) * cn / K0)
    return dict(cn=cn, K0=K0, kappa=kappa, Phi=Phi, d=d, F2h=F2h, rh=rh, UC=UC)

def fourier_check(S, eta, lam, U=80.0, h=2e-3, XI=60.0):
    uu = np.arange(0, U + h / 2, h); kk = S["kappa"](uu)
    w = np.full_like(uu, h); w[0] = w[-1] = h / 2
    xis = np.linspace(0, XI, 3001)
    kh = np.array([2 * np.sum(w * kk * np.cos(x * uu)) for x in xis])
    eh = 2 * eta * lam / (lam ** 2 + xis ** 2)
    i = np.argmin(kh + eh)
    return xis, kh, eh, (kh + eh)[i], xis[i]

def schur(S, eta, lam, U=40.0, h=5e-3, ws=None):
    us = np.arange(-U, U + h / 2, h)
    kv = (S["kappa"](us) + eta * np.exp(-lam * np.abs(us))) / S["cn"]
    out = []
    for w in ws:
        with np.errstate(all="ignore"):
            R = S["Phi"](w, us) - S["d"](np.array([w]))[0] * S["d"](w * np.exp(-us)) * kv
        out.append(np.nansum(np.abs(R)) * h)
    return np.array(out)

if __name__ == "__main__":
    n, eta, lam = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    t0 = time.time(); S = setup(n)
    print(f"n={n}: c_n = {S['cn']:.6f}, kappa(0) = {S['K0']:.6f}, kappa'(0) ~ {(S['kappa'](np.array([1e-6]))[0]-S['K0'])/1e-6:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    xis, kh, eh, mn, xm = fourier_check(S, eta, lam, U=S["UC"])
    print(f"  (A) min_xi (kappa_hat + eps_hat) on [0,60] = {mn:+.4e} at xi = {xm:.3f};  min kappa_hat = {kh.min():+.4e} at xi = {xis[kh.argmin()]:.3f};"
          f"  xi^2 kappa_hat(60) = {60**2*kh[-1]:.4f}", flush=True)
    print(f"  eps cost 2 eta/(lam c_n) = {2*eta/(lam*S['cn']):.4f}", flush=True)
    ws = np.concatenate([[0.0, 1e-14], np.geomspace(1e-12, 1e8, 400)])
    B = schur(S, eta, lam, ws=ws)
    i = np.nanargmax(B)
    print(f"  (B) float sup_w' B(w') = {B[i]:.4f} at w' = {ws[i]:.3g};  B(0) = {B[0]:.4f}, B(1e8) = {B[-1]:.4f}  ({time.time()-t0:.0f}s)", flush=True)
