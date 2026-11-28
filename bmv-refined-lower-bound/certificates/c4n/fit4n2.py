"""Corner-aware allocation fit for E_{n,4} (3x3).  X-coordinates: X1=1, X2=Y=1-V+VS, X3=1-V; x_i = X_i^k.
Vertex 2:  R23 = c2 S Y^e A2,  A2 = 1+(1-S)Ah2,  R21 = c2 - R23                      (e = k n/2 - 1)
Vertex 3:  R32 = c3 S(1-S) Y^e B3,  Q3 = c3 S^2 Y^e (1+(1-S)Ah3),  R31 = c3 - R32 - Q3
Vertex 1:  R12 = c1 S(1-S) Y^m1 Bt1,  R13 = c1 S Y^m1 It13,  Q1 = c1 - R12 - R13 = c1 (1-S)^2 J1
           with linear constraints It13(1,V)=1 and Bt1(1,V) = 1 + m1 V + d_S It13(1,V)  (Q1 = O((1-S)^2)).
Constraints are assembled in mpmath as  slack/nrm = delta/nrm + g.u - sum_t ||M_t u||^2  (well scaled near the corner)."""
import numpy as np, cvxpy as cp, sys, pickle, warnings
import mpmath as mp
from math import comb
warnings.filterwarnings("ignore"); mp.mp.dps = 80
n = int(sys.argv[1]); deg = int(sys.argv[2]) if len(sys.argv) > 2 else 2
k = 1 if n % 4 == 0 else (2 if n % 4 == 2 else 4); N = comb(n + 3, 3); e = k * n // 2 - 1
m1 = max(0, -(-(e - 1) // 2)) if len(sys.argv) <= 3 else int(sys.argv[3])
e3 = e + (1 if m1 >= 1 else 0) if len(sys.argv) <= 4 else int(sys.argv[4])   # Y-exponent of Q3
basis = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]; nb = len(basis)
UN = ["Ah2", "B3", "Ah3", "It", "Bh"]; off = {u: q * nb for q, u in enumerate(UN)}; NU = len(UN) * nb
def hn(xs):
    c = [mp.mpf(1)] + [mp.mpf(0)] * n
    for t in xs:
        for j in range(1, n + 1): c[j] += t * c[j - 1]
    return c[n]
def Dn(*xs): return hn(xs) / N - (xs[0] * xs[1] * xs[2] * xs[3]) ** (mp.mpf(n) / 4)
def point(s, v):
    s = mp.mpf(s); v = mp.mpf(v); X1 = mp.mpf(1); X3 = 1 - v; Y = 1 - v + v * s
    x, y, z = X1**k, Y**k, X3**k; V2 = v * v
    d = dict(c1=Dn(x, x, y, z) / V2, c2=Dn(y, y, x, z) / V2, c3=Dn(z, z, x, y) / V2, p13=Dn(x, x, x, z) / V2,
             p31=Dn(z, z, z, x) / V2, e13=Dn(x, x, z, z) / V2,
             p23r=Dn(y, y, y, z) / (V2 * s * s), p32r=Dn(z, z, z, y) / (V2 * s * s), e23r=Dn(y, y, z, z) / (V2 * s * s),
             p12r=Dn(x, x, x, y) / (V2 * (1 - s)**2), p21r=Dn(y, y, y, x) / (V2 * (1 - s)**2), e12r=Dn(x, x, y, y) / (V2 * (1 - s)**2))
    return s, v, Y, d
def mono(s, v): return [s**i * v**j for (i, j) in basis]
def unit(name, vec):
    out = [mp.mpf(0)] * NU
    for q, val in enumerate(vec): out[off[name] + q] = val
    return out
def lin(*pairs):   # sum of coefficient-vectors
    out = [mp.mpf(0)] * NU
    for c, vec in pairs:
        for q in range(NU): out[q] += c * vec[q]
    return out
def inner_terms(s, v, Y, d):
    """returns dict constraint -> list of (K, I0, L) with I = I0 + L.u ; slack = 1 - sum K I^2 ; plus J1 handled via Q1"""
    mo = mono(s, v); Ye = Y**e; Ym = Y**m1; T = 1 - s
    # dS of monomials at given point (for It13 derivative constraint we only need it at S=1; handled separately)
    A2_L = unit("Ah2", [T * q for q in mo]); A2_0 = mp.mpf(1)
    B3_L = unit("B3", mo)
    IQ3_L = unit("Ah3", [T * q for q in mo]); IQ3_0 = mp.mpf(1)
    # vertex 2: R21/c2 = 1 - S Y^e A2  = T * I21,  I21 = (1 - S Y^e)/T - S Y^e Ah2  (T>0 at samples)
    I21_0 = (1 - s * Ye) / T; I21_L = unit("Ah2", [-s * Ye * q for q in mo])
    # vertex 3: R31/c3 = 1 - S^2 Y^e IQ3 - S T Y^e B3 = T * I31
    Ye3 = Y**e3
    I31_0 = (1 - s * s * Ye3) / T; I31_L = lin((-s * s * Ye3, unit("Ah3", mo)), (-s * Ye, B3_L))
    # vertex 1 (edge constraints built in):  It13 = 1 + T*It,  Bt1 = 1 + m1 V - It(1,V) + T*Bh,
    #   R13/c1 = S Y^m It13, R12/c1 = S T Y^m Bt1, Q1/c1 = T^2 J1, J1 = J1base + S Y^m (Dt - Bh), Dt = (It(1,V)-It(S,V))/(1-S)
    I13_0 = mp.mpf(1); I13_L = unit("It", [T * q for q in mo])
    Bt1_0 = 1 + m1 * v; Bt1_L = lin((mp.mpf(1), unit("It", [-(v**j) for (i, j) in basis])), (mp.mpf(1), unit("Bh", [T * q for q in mo])))
    J1base = (1 - s * Ym * (1 + T * (1 + m1 * v))) / T**2
    Dt = [v**j * sum(s**t for t in range(i)) for (i, j) in basis]
    Q1_0 = J1base; Q1_L = lin((mp.mpf(1), unit("It", [s * Ym * q for q in Dt])), (mp.mpf(1), unit("Bh", [-s * Ym * q for q in mo])))
    c1, c2, c3 = d["c1"], d["c2"], d["c3"]
    return {
     "C1": [(c2**2 * Ye**2 / (d["p23r"] * c1), A2_0, A2_L), (c3**2 * T**2 * Ye**2 / (d["p32r"] * c1), mp.mpf(0), B3_L)],
     "C2": [(c1**2 * s**2 * Ym**2 / (d["p13"] * c2), I13_0, I13_L), (c3**2 * T**2 / (d["p31"] * c2), I31_0, I31_L)],
     "C3": [(c1**2 * s**2 * Ym**2 / (d["p12r"] * c3), Bt1_0, Bt1_L), (c2**2 / (d["p21r"] * c3), I21_0, I21_L)],
     "E13": [(c1**2 * T**2 / (d["e12r"] * d["e13"]), Q1_0, Q1_L),
             (c3**2 * s**2 * Ye3**2 / (d["e23r"] * d["e13"]), IQ3_0, IQ3_L)]}
def norms(s, v, Y):
    return {"C1": (1 - s), "C2": s * (1 - s) * Y**e, "C3": s * Y**e, "E13": s * (1 - s) * Y**m1}
def assemble(samples):
    rows = []
    for (s, v) in samples:
        s, v, Y, d = point(s, v); IT = inner_terms(s, v, Y, d); NR = norms(s, v, Y)
        for cname, lst in IT.items():
            nr = NR[cname]
            delta = 1 - sum(K * I0**2 for K, I0, L in lst)
            g = [-2 * sum(K * I0 * L[q] for K, I0, L in lst) for q in range(NU)]
            Ms = [[mp.sqrt(K / nr) * L[q] for q in range(NU)] for K, I0, L in lst]
            rows.append((cname, float(delta / nr), np.array([float(x / nr) for x in g]), [np.array([float(x) for x in M]) for M in Ms], (float(s), float(v))))
    return rows
def edge_constraints(var):
    """It13(1,V)=1 and Bt1(1,V) = 1 + m1 V + dS It13(1,V) for all V (coefficientwise in V)."""
    cons = []
    maxj = deg
    for j in range(maxj + 1):
        It = sum(var[off["It13"] + q] for q, (a, b) in enumerate(basis) if b == j)
        dIt = sum(a * var[off["It13"] + q] for q, (a, b) in enumerate(basis) if b == j and a >= 1)
        Bt = sum(var[off["Bt1"] + q] for q, (a, b) in enumerate(basis) if b == j)
        cons.append(It == (1 if j == 0 else 0))
        cons.append(Bt == (1 if j == 0 else 0) + (m1 if j == 1 else 0) + dIt)
    return cons
def solve(rows):
    u = cp.Variable(NU); eta = cp.Variable(); cons = [eta <= 2, cp.norm(u, "inf") <= 80]
    for cname, dl, g, Ms, loc in rows:
        cons.append(dl + g @ u - sum(cp.sum_squares(M @ u) for M in Ms) >= eta)
    pr = cp.Problem(cp.Maximize(eta), cons)
    try: pr.solve(solver=cp.CLARABEL)
    except Exception: pr.solve(solver=cp.SCS, max_iters=200000, eps=1e-11)
    return eta.value, u.value, pr.status
def evaluate(rows, uval):
    out = {}
    for cname, dl, g, Ms, loc in rows:
        val = dl + g @ uval - sum(float(M @ uval)**2 for M in Ms)
        out.setdefault(cname, []).append(val)
    return {c: min(v) for c, v in out.items()}
if __name__ == "__main__":
    print(f"n={n}: k={k}, e={e}, m1={m1}, e3={e3}, deg={deg}", flush=True)
    base = [(s, v) for s in np.linspace(0.02, 0.98, 13) for v in np.linspace(0.05, 1, 11)]
    base += [(s, v) for s in [0.002, 0.998] for v in np.linspace(0.02, 1, 8)]
    base += [(s, v) for s in np.linspace(0.02, 0.98, 13) for v in [0.0005, 0.003]]
    base += [(s, v) for s in [0.002, 0.01, 0.998, 0.99] for v in [0.0005, 0.003, 0.01]]
    base += [(r * np.cos(t), 1 - r * np.sin(t)) for r in [3e-3, 3e-2, 0.15] for t in np.linspace(0.05, 1.52, 6)]
    rows = assemble(base); print("assembled", len(rows), "rows", flush=True)
    check = [(s, v) for s in np.linspace(0.01, 0.99, 25) for v in np.linspace(0.01, 1, 22)]
    check += [(r * np.cos(t), 1 - r * np.sin(t)) for r in [1e-4, 1e-3, 1e-2, 0.05] for t in np.linspace(0.02, 1.55, 10)]
    check += [(s, v) for s in [1e-4, 1 - 1e-4] for v in np.linspace(0.01, 1, 12)] + [(s, v) for s in np.linspace(0.02, 0.98, 25) for v in [1e-4, 1e-3]]
    check += [(s, v) for s in [1e-4, 1e-3, 1 - 1e-3, 1 - 1e-4] for v in [1e-4, 1e-3, 3e-3]]
    crow = assemble(check)
    for it in range(6):
        eta, uval, st = solve(rows)
        ev = evaluate(crow, uval)
        print(f"iter {it}: {st} eta={eta:.4f} rows={len(rows)} check-min (normalised):", {c: f"{v:+.3e}" for c, v in ev.items()}, flush=True)
        vals = sorted(((r[1] + r[2] @ uval - sum(float(M @ uval)**2 for M in r[3]), r[0], r[4]) for r in rows))[:8]
        print("   worst training rows:", [(f"{a:+.2e}", c, tuple(round(x, 4) for x in l)) for a, c, l in vals], flush=True)
        if all(v > 0.3 * eta for v in ev.values()): break
        # add worst check rows
        worst = sorted(range(len(crow)), key=lambda i: crow[i][1] + crow[i][2] @ uval - sum(float(M @ uval)**2 for M in crow[i][3]))[:40]
        rows += [crow[i] for i in worst]
    pickle.dump({"n": n, "k": k, "e": e, "m1": m1, "e3": e3, "deg": deg, "basis": basis, "UN": UN,
                 **{u: uval[off[u]:off[u] + nb] for u in UN}, "eta": eta}, open(f"fit2_n{n}.pkl", "wb"))
