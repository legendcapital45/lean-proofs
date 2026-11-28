"""Fit the allocation for E_{n,4} (3x3) by SOCP + cutting planes.  Same circuits as the (4,4) case;
the factor Y (= X2) in R23, R32, Q3 becomes Y^e with e = k n/2 - 1 (vanishing order needed at y=z=0).
Data are computed directly from the definition with mpmath (60 digits), so no cancellation issues."""
import numpy as np, cvxpy as cp, sys, pickle, warnings, json
import mpmath as mp
from math import comb
from fractions import Fraction
warnings.filterwarnings("ignore"); mp.mp.dps = 60
n = int(sys.argv[1]); deg = int(sys.argv[2]) if len(sys.argv) > 2 else 2
k = 1 if n % 4 == 0 else (2 if n % 4 == 2 else 4); N = comb(n + 3, 3); e = k * n // 2 - 1
def hn(xs):
    c = [mp.mpf(1)] + [mp.mpf(0)] * n
    for t in xs:
        for j in range(1, n + 1): c[j] += t * c[j - 1]
    return c[n]
def Dn(*xs): return hn(xs) / N - (xs[0] * xs[1] * xs[2] * xs[3]) ** (mp.mpf(n) / 4)
def data(S, V):
    out = {kk: np.zeros(len(S)) for kk in ["c1","c2","c3","p13","p31","p23r","p32r","p12r","p21r","e12r","e23r","e13"]}
    for t, (s, v) in enumerate(zip(S, V)):
        s = mp.mpf(s); v = mp.mpf(v)
        X1, X3 = mp.mpf(1), 1 - v; X2 = 1 - v + v * s
        x, y, z = X1**k, X2**k, X3**k
        V2 = v * v
        out["c1"][t] = Dn(x, x, y, z) / V2; out["c2"][t] = Dn(y, y, x, z) / V2; out["c3"][t] = Dn(z, z, x, y) / V2
        out["p13"][t] = Dn(x, x, x, z) / V2; out["p31"][t] = Dn(z, z, z, x) / V2; out["e13"][t] = Dn(x, x, z, z) / V2
        out["p23r"][t] = Dn(y, y, y, z) / (V2 * s * s); out["p32r"][t] = Dn(z, z, z, y) / (V2 * s * s); out["e23r"][t] = Dn(y, y, z, z) / (V2 * s * s)
        out["p12r"][t] = Dn(x, x, x, y) / (V2 * (1 - s)**2); out["p21r"][t] = Dn(y, y, y, x) / (V2 * (1 - s)**2); out["e12r"][t] = Dn(x, x, y, y) / (V2 * (1 - s)**2)
    out["Y"] = 1 - V + V * S
    return out
basis = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]
def M(S, V): return np.stack([S**i * V**j for (i, j) in basis], 1)
UN = ["Jh1", "B1", "Ah2", "B3", "Ah3"]
def terms(S, V, d, P, lib):
    Y = d["Y"]; Ye = Y**e; mul = (lambda a, b: cp.multiply(a, b)) if lib == "cp" else (lambda a, b: a * b)
    A2 = 1 + mul(1 - S, P["Ah2"])
    I13 = (2 - S) - mul((1 - S)**2, P["Jh1"]) - mul(1 - S, P["B1"])
    base31 = (1 - S**2 * Ye) / (1 - S); base21 = (1 - S * Ye) / (1 - S)
    I31 = base31 - mul(S**2 * Ye, P["Ah3"]) - mul(S * Ye, P["B3"])
    I21 = base21 - mul(S * Ye, P["Ah2"])
    J1 = 1 + mul(S, P["Jh1"]); IQ3 = 1 + mul(1 - S, P["Ah3"])
    c1, c2, c3 = d["c1"], d["c2"], d["c3"]
    return {"C1": [(c2**2 * Ye**2 / (d["p23r"] * c1), A2), (c3**2 * (1 - S)**2 * Ye**2 / (d["p32r"] * c1), P["B3"])],
            "C2": [(c1**2 * S**2 / (d["p13"] * c2), I13), (c3**2 * (1 - S)**2 / (d["p31"] * c2), I31)],
            "C3": [(c1**2 * S**2 / (d["p12r"] * c3), P["B1"]), (c2**2 / (d["p21r"] * c3), I21)],
            "E13": [(c1**2 * (1 - S)**2 / (d["e12r"] * d["e13"]), J1), (c3**2 * S**2 * Ye**2 / (d["e23r"] * d["e13"]), IQ3)]}
def norms(S, V, Y):
    Ye = Y**e
    return {"C1": (1 - S), "C2": S * (1 - S) * Ye, "C3": S * Ye, "E13": S * (1 - S) * Ye}
def solve(S, V, d):
    Mm = M(S, V); var = {kk: cp.Variable(len(basis)) for kk in UN}
    P = {kk: Mm @ var[kk] for kk in UN}
    T = terms(S, V, d, P, "cp"); Nn = norms(S, V, d["Y"])
    eta = cp.Variable(); cons = [eta <= 2]
    for kk, lst in T.items():
        cons.append(sum(cp.multiply(a, cp.square(b)) for a, b in lst) <= 1 - eta * Nn[kk])
    for kk in UN: cons.append(cp.norm(var[kk], "inf") <= 60)
    pr = cp.Problem(cp.Maximize(eta), cons)
    try: pr.solve(solver=cp.CLARABEL)
    except Exception: pr.solve(solver=cp.SCS, max_iters=100000, eps=1e-10)
    return eta.value, {kk: var[kk].value for kk in UN}, pr.status
def check(coef, S, V, d):
    Mm = M(S, V); P = {kk: Mm @ coef[kk] for kk in UN}
    T = terms(S, V, d, P, "np"); Nn = norms(S, V, d["Y"])
    return {kk: (1 - sum(a * b**2 for a, b in lst)) / Nn[kk] for kk, lst in T.items()}
if __name__ == "__main__":
    g = np.linspace(0.01, 0.99, 22)
    Ss, Vs = np.meshgrid(g, np.linspace(0.02, 1, 18)); S = Ss.ravel(); V = Vs.ravel()
    extra = []
    for s in [1e-3, 3e-3, 1 - 1e-3, 1 - 3e-3]:
        for v in np.linspace(0.001, 1, 12): extra.append((s, v))
    for r in [1e-3, 1e-2, 3e-2, 0.1]:
        for th in np.linspace(0.02, np.pi / 2 - 0.02, 8): extra.append((r * np.cos(th), 1 - r * np.sin(th)))
    for s in np.linspace(0.01, 0.99, 22): extra += [(s, 1e-3), (s, 1e-2)]
    E = np.array(extra); S = np.concatenate([S, E[:, 0]]); V = np.concatenate([V, E[:, 1]])
    fg = np.linspace(2e-4, 1 - 2e-4, 70); fv = np.linspace(2e-4, 1, 50)
    FS, FV = np.meshgrid(fg, fv); FS = FS.ravel(); FV = FV.ravel()
    rr = np.logspace(-4, -0.5, 20); tt = np.linspace(0.002, np.pi / 2 - 0.002, 20)
    R_, T_ = np.meshgrid(rr, tt)
    FS = np.concatenate([FS, (R_ * np.cos(T_)).ravel()]); FV = np.concatenate([FV, (1 - R_ * np.sin(T_)).ravel()])
    d = data(S, V); fd = data(FS, FV)
    for it in range(8):
        eta, coef, st = solve(S, V, d)
        res = check(coef, FS, FV, fd)
        worst = {kk: (float(np.min(v)), FS[np.argmin(v)], FV[np.argmin(v)]) for kk, v in res.items()}
        print(f"n={n} iter {it}: {st} eta={eta:.4f} samples={len(S)} fine min:",
              {kk: f"{w[0]:+.3e}@({w[1]:.2e},{w[2]:.2e})" for kk, w in worst.items()}, flush=True)
        bad = []
        for kk, v in res.items():
            idx = np.argsort(v)[:15]; bad += [(FS[i], FV[i]) for i in idx if v[i] < 0.5 * eta]
        if not bad: break
        B = np.array(bad); S = np.concatenate([S, B[:, 0]]); V = np.concatenate([V, B[:, 1]]); d = data(S, V)
    pickle.dump({"n": n, "deg": deg, "e": e, "basis": basis, **coef, "eta": eta}, open(f"fit_n{n}.pkl", "wb"))
