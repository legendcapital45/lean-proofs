"""Design of the comparison operator and of the Schur weight for Part (B_n) (float, non-rigorous; any choice is valid).
  P = D (k*) D  [+ v (x) v, a rank-one PSD term, with --rank1],   R = T_1 - P,
  h = piecewise-linear interpolation (nodes S0 + j DS) of the Perron vector of |R|, floored at FLOOR.
v is the top eigenfunction of R scaled by sqrt(eigenvalue), interpolated on dyadic nodes of [-20, 20] (zero at the
ends).  usage: python weight_design.py n eta lam [--rank1]  -> weight_n{n}.json"""
import sys, json, numpy as np
from scipy.sparse.linalg import eigsh
import schur_clean as SC

def residual_matrix(n, eta, lam, h=0.02, smin=-45.0, smax=25.0):
    S = SC.setup(n); s = np.arange(smin, smax + h / 2, h); N = len(s)
    R = np.empty((N, N))
    for i in range(N):
        u = s[i] - s; w = np.exp(s[i])
        with np.errstate(all="ignore"):
            kv = (S["kappa"](u) + eta * np.exp(-lam * np.abs(u))) / S["cn"]
            R[i] = S["Phi"](w, u) - S["d"](np.array([w]))[0] * S["d"](np.exp(s)) * kv
    R = np.nan_to_num(R)
    return s, (R + R.T) / 2

def hfun(nodes, vals, floor, s):
    return np.maximum(floor, np.interp(s, nodes, vals, left=floor, right=floor))

if __name__ == "__main__":
    n, eta, lam = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); rank1 = "--rank1" in sys.argv
    S0, S1, DS, FLOOR = -20.0, 15.0, 0.5, 0.2
    for a in sys.argv[4:]:
        if a.startswith("--ds="): DS = float(a[5:])
        if a.startswith("--floor="): FLOOR = float(a[8:])
        if a.startswith("--out="): OUT = a[6:]
    OUT = next((a[6:] for a in sys.argv[4:] if a.startswith("--out=")), f"weight_n{n}.json")
    h = 0.02
    s, R = residual_matrix(n, eta, lam, h=h)
    out = dict(n=n, eta=eta, lam=lam, S0=S0, S1=S1, DS=DS, FLOOR=FLOOR)
    print(f"n={n} eta={eta} lam={lam}: unweighted Schur sup of R = {np.abs(R).sum(1).max() * h:.4f}", flush=True)
    if rank1:
        ev, vec = eigsh(R * h, k=1, which="LA"); mu, e = ev[0], vec[:, 0]
        e = e * np.sign(e[np.argmax(np.abs(e))])
        vf = np.sqrt(mu / h) * e
        V0, DV = -20.0, 0.25
        vn = V0 + DV * np.arange(int(40 / DV) + 1)
        ys = np.round(np.interp(vn, s, vf), 9); ys[0] = 0.0; ys[-1] = 0.0
        vs = np.interp(s, vn, ys, left=0.0, right=0.0)
        R = R - np.outer(vs, vs)
        out["v"] = dict(x0=V0, dx=DV, ys=[float(y) for y in ys])
        print(f"  rank-one term: top eigenvalue of R = {mu:.4f}; max v = {ys.max():.4f}; v(-20+) = {ys[1]:.2e}, v(20-) = {ys[-2]:.2e}")
    A = np.abs(R) * h
    print(f"  unweighted Schur sup of R' = {A.sum(1).max():.4f};  lambda_min(R') = {np.linalg.eigvalsh(R * h)[0]:.4f}")
    ev, vec = eigsh((A + A.T) / 2, k=1, which="LA"); v = np.abs(vec[:, 0]); v /= v.max()
    print(f"  Perron eigenvalue of |R'| = {ev[0]:.4f}")
    nodes = np.arange(S0, S1 + DS / 2, DS)
    vals = np.round(np.maximum(FLOOR, np.interp(nodes, s, v)), 3)
    hh = hfun(nodes, vals, FLOOR, s)
    rs = (A @ hh) / hh
    print(f"  weighted Schur sup with piecewise-linear h (nodes {S0}:{DS}:{S1}, floor {FLOOR}) = {rs.max():.4f} at w' = {np.exp(s[rs.argmax()]):.3g}")
    out["vals"] = [float(x) for x in vals]
    json.dump(out, open(OUT, "w"), indent=1); print(f"  -> {OUT}")
