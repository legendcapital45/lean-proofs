"""Fit polynomial allocations (Jh1, B1, Ah2, B3, Ah3) by an SOCP with cutting planes.
Resource constraints (all must hold on the unit square):
  C1 : c2^2 Y^2 A2^2/p23r + c3^2 (1-S)^2 Y^2 B3^2/p32r <= c1        A2  = 1+(1-S)Ah2
  C2 : c1^2 S^2 I13^2/p13 + c3^2 (1-S)^2 I31^2/p31   <= c2          I13 = (2-S)-(1-S)^2 Jh1-(1-S)B1
  C3 : c1^2 S^2 B1^2/p12r + c2^2 I21^2/p21r          <= c3          I31 = 1+S+V S^2-S^2 Y Ah3-S Y B3
  E13: c1^2 (1-S)^2 J1^2/e12r + c3^2 S^2 Y^2 IQ3^2/e23r <= e13      I21 = 1+S V-S Y Ah2
                                                                    J1 = 1+S Jh1,  IQ3 = 1+(1-S)Ah3
"""
import numpy as np, cvxpy as cp, sys, pickle, warnings
warnings.filterwarnings("ignore")
from polys44 import F
deg = int(sys.argv[1]) if len(sys.argv) > 1 else 2
def ev(p, S, V):
    out = np.zeros_like(S)
    for (i, j), c in p.to_dict().items():
        out += float(c) * S**int(i) * V**int(j)
    return out
KEYS = ["c1", "c2", "c3", "p13", "p31", "p23r", "p32r", "p12r", "p21r", "e12r", "e23r", "e13"]
def data(S, V):
    d = {k: ev(F[k], S, V) for k in KEYS}
    d["Y"] = 1 - V + V * S
    return d
basis = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]
def M(S, V): return np.stack([S**i * V**j for (i, j) in basis], 1)
UN = ["Jh1", "B1", "Ah2", "B3", "Ah3"]
def terms(S, V, d, P, lib):
    """return dict of (coef, inner) per constraint; P maps unknown -> evaluated poly (cp expr or array)"""
    Y = d["Y"]; mul = (lambda a, b: cp.multiply(a, b)) if lib == "cp" else (lambda a, b: a * b)
    A2 = 1 + mul(1 - S, P["Ah2"])
    I13 = (2 - S) - mul((1 - S)**2, P["Jh1"]) - mul(1 - S, P["B1"])
    I31 = 1 + S + V * S**2 - mul(S**2 * Y, P["Ah3"]) - mul(S * Y, P["B3"])
    I21 = 1 + S * V - mul(S * Y, P["Ah2"])
    J1 = 1 + mul(S, P["Jh1"]); IQ3 = 1 + mul(1 - S, P["Ah3"])
    c1, c2, c3 = d["c1"], d["c2"], d["c3"]
    return {
      "C1": [(c2**2 * Y**2 / (d["p23r"] * c1), A2), (c3**2 * (1 - S)**2 * Y**2 / (d["p32r"] * c1), P["B3"])],
      "C2": [(c1**2 * S**2 / (d["p13"] * c2), I13), (c3**2 * (1 - S)**2 / (d["p31"] * c2), I31)],
      "C3": [(c1**2 * S**2 / (d["p12r"] * c3), P["B1"]), (c2**2 / (d["p21r"] * c3), I21)],
      "E13": [(c1**2 * (1 - S)**2 / (d["e12r"] * d["e13"]), J1), (c3**2 * S**2 * Y**2 / (d["e23r"] * d["e13"]), IQ3)]}
def norms(S, V, Y):
    return {"C1": (1 - S), "C2": S * (1 - S) * Y, "C3": S * Y, "E13": S * (1 - S) * Y}
def solve(S, V):
    d = data(S, V); Mm = M(S, V)
    var = {k: cp.Variable(len(basis)) for k in UN}
    P = {k: Mm @ var[k] for k in UN}
    T = terms(S, V, d, P, "cp"); N = norms(S, V, d["Y"])
    eta = cp.Variable(); cons = [eta <= 2]
    for k, lst in T.items():
        cons.append(sum(cp.multiply(a, cp.square(b)) for a, b in lst) <= 1 - eta * N[k])
    for k in UN: cons.append(cp.norm(var[k], "inf") <= 30)
    pr = cp.Problem(cp.Maximize(eta), cons)
    try: pr.solve(solver=cp.CLARABEL)
    except Exception: pr.solve(solver=cp.SCS, max_iters=100000, eps=1e-10)
    return eta.value, {k: var[k].value for k in UN}, pr.status
def check(coef, S, V):
    d = data(S, V); Mm = M(S, V)
    P = {k: Mm @ coef[k] for k in UN}
    T = terms(S, V, d, P, "np"); N = norms(S, V, d["Y"])
    res = {}
    for k, lst in T.items():
        sl = 1 - sum(a * b**2 for a, b in lst)
        res[k] = sl / N[k]
    return res
if __name__ == "__main__":
    g = np.linspace(0.01, 0.99, 25)
    Ss, Vs = np.meshgrid(g, np.linspace(0.02, 1, 20)); S = Ss.ravel(); V = Vs.ravel()
    # add near-edge / near-corner samples
    extra = []
    for s in [1e-3, 3e-3, 1 - 1e-3, 1 - 3e-3]:
        for v in np.linspace(0.001, 1, 15): extra.append((s, v))
    for r in [1e-3, 1e-2, 3e-2, 0.1]:
        for th in np.linspace(0.02, np.pi / 2 - 0.02, 9): extra.append((r * np.cos(th), 1 - r * np.sin(th)))
    for s in np.linspace(0.01, 0.99, 25): extra += [(s, 1e-3), (s, 1e-2)]
    E = np.array(extra); S = np.concatenate([S, E[:, 0]]); V = np.concatenate([V, E[:, 1]])
    fg = np.linspace(1e-4, 1 - 1e-4, 300); fv = np.linspace(1e-4, 1, 200)
    FS, FV = np.meshgrid(fg, fv); FS = FS.ravel(); FV = FV.ravel()
    # corner-refined check points
    rr = np.logspace(-5, -0.5, 60); tt = np.linspace(0.001, np.pi / 2 - 0.001, 60)
    R_, T_ = np.meshgrid(rr, tt)
    FS = np.concatenate([FS, (R_ * np.cos(T_)).ravel()]); FV = np.concatenate([FV, (1 - R_ * np.sin(T_)).ravel()])
    for it in range(12):
        eta, coef, st = solve(S, V)
        res = check(coef, FS, FV)
        worst = {k: (float(np.min(v)), FS[np.argmin(v)], FV[np.argmin(v)]) for k, v in res.items()}
        print(f"iter {it}: status {st}  eta={eta:.4f}  samples={len(S)}  fine-grid min normalized slack:",
              {k: f"{w[0]:+.3e}@({w[1]:.2e},{w[2]:.2e})" for k, w in worst.items()}, flush=True)
        bad = []
        for k, v in res.items():
            idx = np.argsort(v)[:20]
            bad += [(FS[i], FV[i]) for i in idx if v[i] < 0.5 * eta]
        if not bad: break
        B = np.array(bad); S = np.concatenate([S, B[:, 0]]); V = np.concatenate([V, B[:, 1]])
    pickle.dump({"deg": deg, "basis": basis, **coef, "eta": eta}, open(f"fit_deg{deg}.pkl", "wb"))
