"""Design of the comparison operator and of the Schur weight for Part (B_n) (float, non-rigorous; any choice is valid).
  P = D (k*) D  [+ sum_i v_i (x) v_i, rank-one PSD terms: --rank1 (one), --rank=K (K terms)],   R = T_1 - P,
  h = piecewise-linear interpolation (nodes S0 + j DS) of the Perron vector of |R|, floored at FLOOR.
v is the top eigenfunction of R scaled by sqrt(eigenvalue), interpolated on dyadic nodes of [-20, 20] (zero at the
ends); with --rank=K the top K positive eigenfunctions are used, and --optd then optimises the multiplier for K terms
(or for --optk=K' terms: a multiplier optimised for fewer terms varies less, which keeps the rigorous box errors small).
usage: python weight_design.py n eta lam [--rank1 | --rank=K] [--optd]  -> weight_n{n}.json"""
import sys, json, numpy as np
from scipy.sparse.linalg import eigsh
import schur_clean as SC

def matrices(n, eta, lam, h=0.02, smin=-45.0, smax=25.0):
    """PHI (kernel of T_1), KV (k(s_i - s_j)) and d0 on the grid s (log w'), symmetrized"""
    S = SC.setup(n); s = np.arange(smin, smax + h / 2, h); N = len(s)
    PHI = np.empty((N, N)); KV = np.empty((N, N))
    for i in range(N):
        u = s[i] - s; w = np.exp(s[i])
        with np.errstate(all="ignore"):
            KV[i] = (S["kappa"](u) + eta * np.exp(-lam * np.abs(u))) / S["cn"]
            PHI[i] = S["Phi"](w, u)
    PHI = np.nan_to_num((PHI + PHI.T) / 2); KV = np.nan_to_num((KV + KV.T) / 2)
    return s, PHI, KV, S["d"](np.exp(s))


def residual_matrix(n, eta, lam, h=0.02, smin=-45.0, smax=25.0, mfun=None):
    s, PHI, KV, d0 = matrices(n, eta, lam, h, smin, smax)
    d = d0 * (mfun(s) if mfun is not None else 1.0)
    return s, PHI - np.outer(d, d) * KV


MC = np.arange(-4, 8.01, 1.5)           # centres of the Gaussian bumps of log m (optimisation only; m = 1 far left)


def optimize_m(n, eta, lam, K=1):
    """minimise the Perron eigenvalue of |R - top K positive eigencomponents| over d = d0 exp(sum c_k G_k) (coarse grid)"""
    from scipy.optimize import minimize
    h = 0.05; s, PHI, KV, d0 = matrices(n, eta, lam, h=h, smin=-30.0, smax=20.0)
    PHI = PHI * h; KV = KV * h
    def g(c, x): return sum(ci * np.exp(-0.5 * ((x - sk) / 1.2) ** 2) for ci, sk in zip(c, MC))
    def perron(c):
        d = d0 * np.exp(g(c, s)); R = PHI - np.outer(d, d) * KV
        ev, V = eigsh(R, k=K, which="LA"); Rp = R
        for i in range(K):
            if ev[i] > 0: Rp = Rp - ev[i] * np.outer(V[:, i], V[:, i])
        return eigsh(np.abs(Rp), k=1, which="LA")[0][0]
    c0 = np.zeros(len(MC)); p0 = perron(c0)
    res = minimize(perron, c0, method="Nelder-Mead", options=dict(maxfev=600 if K == 1 else 800, xatol=1e-4, fatol=1e-5))
    print(f"  multiplier optimisation (coarse grid): Perron {p0:.4f} -> {res.fun:.4f}", flush=True)
    return lambda x: np.exp(g(res.x, x))

def hfun(nodes, vals, floor, s):
    return np.maximum(floor, np.interp(s, nodes, vals, left=floor, right=floor))

if __name__ == "__main__":
    n, eta, lam = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); rank1 = "--rank1" in sys.argv
    KR = next((int(a[7:]) for a in sys.argv[4:] if a.startswith("--rank=")), 1 if rank1 else 0)
    rank1 = KR >= 1
    S0, S1, DS, FLOOR = -20.0, 15.0, 0.5, 0.2
    for a in sys.argv[4:]:
        if a.startswith("--ds="): DS = float(a[5:])
        if a.startswith("--floor="): FLOOR = float(a[8:])
        if a.startswith("--out="): OUT = a[6:]
    OUT = next((a[6:] for a in sys.argv[4:] if a.startswith("--out=")), f"weight_n{n}.json")
    h = 0.02
    out = dict(n=n, eta=eta, lam=lam, S0=S0, S1=S1, DS=DS, FLOOR=FLOOR)
    mfun = None
    MF = next((x[8:] for x in sys.argv[4:] if x.startswith("--mfrom=")), None)   # reuse the multiplier of a stored design
    if MF is not None:
        mm = json.load(open(MF))["m"]; out["m"] = mm
        xn0 = mm["x0"] + mm["dx"] * np.arange(len(mm["ys"])); ym0 = np.array(mm["ys"])
        mfun = lambda x: 1.0 + np.interp(x, xn0, ym0, left=0.0, right=0.0)
        print(f"  multiplier m taken from {MF}, range [{1 + ym0.min():.4f}, {1 + ym0.max():.4f}]", flush=True)
    elif "--optd" in sys.argv:
        KO = next((int(x[7:]) for x in sys.argv[4:] if x.startswith("--optk=")), max(KR, 1))   # terms the multiplier is optimised for
        mraw = optimize_m(n, eta, lam, KO)
        X0, DX = -15.0, 0.25
        xn = X0 + DX * np.arange(int(30 / DX) + 1)
        ym = np.round(mraw(xn) - 1.0, 6); ym[0] = 0.0; ym[-1] = 0.0
        out["m"] = dict(x0=X0, dx=DX, ys=[float(y) for y in ym])
        mfun = lambda x: 1.0 + np.interp(x, xn, ym, left=0.0, right=0.0)
        print(f"  multiplier m = 1 + PLin on [{X0},{-X0}], range [{1 + ym.min():.4f}, {1 + ym.max():.4f}]", flush=True)
    s, R = residual_matrix(n, eta, lam, h=h, mfun=mfun)
    print(f"n={n} eta={eta} lam={lam}: unweighted Schur sup of R = {np.abs(R).sum(1).max() * h:.4f}", flush=True)
    if rank1:
        ev, vec = eigsh(R * h, k=KR, which="LA")
        order = np.argsort(ev)[::-1]; ev, vec = ev[order], vec[:, order]
        V0, DV = -20.0, 0.25
        vn = V0 + DV * np.arange(int(40 / DV) + 1)
        terms = []
        for i in range(KR):
            mu, e = ev[i], vec[:, i]
            if mu <= 0: break
            e = e * np.sign(e[np.argmax(np.abs(e))])
            vf = np.sqrt(mu / h) * e
            ys = np.round(np.interp(vn, s, vf), 9); ys[0] = 0.0; ys[-1] = 0.0
            vs = np.interp(s, vn, ys, left=0.0, right=0.0)
            R = R - np.outer(vs, vs)
            terms.append(dict(x0=V0, dx=DV, ys=[float(y) for y in ys]))
            print(f"  rank-one term {i + 1}: eigenvalue of R = {mu:.4f}; max |v| = {np.abs(ys).max():.4f}; v(-20+) = {ys[1]:.2e}, v(20-) = {ys[-2]:.2e}")
        if KR == 1 and terms: out["v"] = terms[0]       # single term: the original key (n <= 10 designs)
        else: out["vs"] = terms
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
