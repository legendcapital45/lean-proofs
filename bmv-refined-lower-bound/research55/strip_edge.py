"""Exact strip certificate next to either tight edge (real B).
edge 0 (y = z): S = h*t,      basis (W0, t*h*W1)    with W0 = edge squares centred at vertex 1
edge 1 (y = x): S = 1 - h*t,  basis (W0', t*h*W1')  with W0' = edge squares centred at vertex 3
Polynomial Gram G~(t,V) of degree (5,3); SCS solve; rational rounding; exact projection per (t^P V^Q) group;
exact Bernstein Gram matrices on [0,1] x [v0,v1]; exact LDL^T."""
import sys, time, numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
from math import comb
import flint
import strip as ST, sos_cert as SC, blowup_test as BT
PS, QV = ST.PS, ST.QV
LABEL = "real"
def setup(edge):
    model = SC.Model("real")
    if edge == 0: return ST.setup(model)
    import edge1; return edge1.setup1()
def reexpand(Eco, edge, h):
    """E as polynomial in (t,V): S = h t (edge 0) or S = 1 - h t (edge 1)"""
    out = {}
    for (p, q), d in Eco.items():
        if edge == 0: terms = [(p, h ** p)]
        else: terms = [(k, Fr(comb(p, k)) * (-h) ** k) for k in range(p + 1)]
        for k, f in terms:
            tgt = out.setdefault((k, q), {})
            for g, v in d.items(): tgt[g] = tgt.get(g, 0) + f * v
    return {pq: {g: v for g, v in d.items() if v != 0} for pq, d in out.items()}
def run(edge, h, v0, v1, D=10**6):
    t0 = time.time(); bases, Eco = setup(edge); Et = reexpand(Eco, edge, h)
    Bs = {k: w0 + [{e: c * h for e, c in p.items()} for p in w1] for k, (w0, w1) in bases.items()}
    n0s = {k: len(w0) for k, (w0, w1) in bases.items()}
    sh = lambda k, i, j: 2 - ((1 if i < n0s[k] else 0) + (1 if j < n0s[k] else 0))
    prods = {(k, i, j): ST.poly_mul(Bs[k][i], Bs[k][j]) for k in Bs for i in range(len(Bs[k])) for j in range(i, len(Bs[k]))}
    gset = set(g for d in Et.values() for g in d)
    for pr in prods.values(): gset |= set(pr)
    gidx = {g: r for r, g in enumerate(sorted(gset))}; NG = len(gidx)
    scale = float(max(abs(v) for d in Et.values() for v in d.values()))
    TS = np.array(ST.bern_T(PS, Fr(0), Fr(1)), float); TV = np.array(ST.bern_T(QV, v0, v1), float)
    G = {(k, p, q): cp.Variable((len(Bs[k]),) * 2, symmetric=True) for k in Bs for p in range(PS + 1) for q in range(QV + 1)}
    eps = cp.Variable(); cons = [eps <= 1]
    mats = {}
    for k in Bs:
        n = len(Bs[k]); rows = {0: [], 1: [], 2: []}
        for (kk, i, j), pr in prods.items():
            if kk == k:
                for g, v in pr.items(): rows[sh(k, i, j)].append((gidx[g], i * n + j, float(v) * (1 if i == j else 2)))
        mats[k] = {s: (sp.csr_matrix(([r[2] for r in rr], ([r[0] for r in rr], [r[1] for r in rr])), shape=(NG, n * n)) if rr else None) for s, rr in rows.items()}
    for P in range(PS + 3):
        for Q in range(QV + 1):
            terms = [(mats[k][s], G[(k, P - s, Q)]) for k in Bs for s in (0, 1, 2) if 0 <= P - s <= PS and mats[k][s] is not None]
            target = np.zeros(NG)
            for g, v in Et.get((P, Q), {}).items(): target[gidx[g]] = float(v) / scale
            if not terms:
                assert not np.any(target); continue
            act = sorted(set().union(*[set(M.nonzero()[0]) for M, _ in terms]))
            assert all(target[r] == 0 for r in set(range(NG)) - set(act)), "unreachable target"
            sel = sp.csr_matrix((np.ones(len(act)), (range(len(act)), act)), shape=(len(act), NG))
            cons.append(sum(sel @ (M @ cp.vec(Gv, order="C")) for M, Gv in terms) == target[act])
    for k in Bs:
        n = len(Bs[k])
        for a in range(PS + 1):
            for b in range(QV + 1):
                cons.append(sum(TS[a, p] * TV[b, q] * G[(k, p, q)] for p in range(PS + 1) for q in range(QV + 1)) - eps * np.eye(n) >> 0)
    pr = cp.Problem(cp.Maximize(eps), cons); pr.solve(solver=cp.SCS, max_iters=40000, eps_abs=1e-9, eps_rel=1e-9)
    print(f"  edge {edge}, box t in [0,1] (h={h}), V in [{v0},{v1}]: SCS {pr.status}, margin {float(eps.value):.4e} ({time.time()-t0:.0f}s)", flush=True)
    if eps.value is None or eps.value < 1e-5: print("  margin too small; not attempting exact certificate"); return False
    x = {}
    for (k, p, q), Gv in G.items():
        M = Gv.value * scale; n = M.shape[0]
        for i in range(n):
            for j in range(i, n): x[(k, p, q, i, j)] = Fr(round(M[i, j] * D), D)
    groups = {}
    for key in x:
        k, p, q, i, j = key; groups.setdefault((p + sh(k, i, j), q), []).append(key)
    for (P, Q), keys in groups.items():
        target = Et.get((P, Q), {}); cur = {}
        for key in keys:
            k, p, q, i, j = key; m_ = 1 if i == j else 2
            for g, v in prods[(k, i, j)].items(): cur[g] = cur.get(g, 0) + m_ * v * x[key]
        res = {g: target.get(g, 0) - cur.get(g, 0) for g in set(target) | set(cur)}
        if all(v == 0 for v in res.values()): continue
        rows = sorted(res); ridx = {g: r for r, g in enumerate(rows)}
        cols = {key: {ridx[g]: (1 if key[3] == key[4] else 2) * v for g, v in prods[(key[0], key[3], key[4])].items() if g in ridx} for key in keys}
        nr = len(rows); M = flint.fmpq_mat(nr, nr); acc = {}
        for col in cols.values():
            it_ = list(col.items())
            for a, va in it_:
                for b, vb in it_: acc[(a, b)] = acc.get((a, b), 0) + va * vb
        for (a, b), v in acc.items(): M[a, b] = flint.fmpq(v.numerator, v.denominator)
        R, rank = M.rref(); piv = []; rr = 0
        for c_ in range(nr):
            if rr < rank and R[rr, c_] != 0: piv.append(c_); rr += 1
        MS = flint.fmpq_mat(rank, rank); rS = flint.fmpq_mat(rank, 1)
        for u_, pu in enumerate(piv):
            rv = res[rows[pu]]; rS[u_, 0] = flint.fmpq(rv.numerator, rv.denominator)
            for w_, pw in enumerate(piv): MS[u_, w_] = M[pu, pw]
        yv = MS.solve(rS); y = {piv[u_]: Fr(int(flint.fmpq(yv[u_, 0]).p), int(flint.fmpq(yv[u_, 0]).q)) for u_ in range(rank)}
        for key, col in cols.items(): x[key] += sum(v * y.get(r, 0) for r, v in col.items())
    tot = {}
    for (k, p, q, i, j), val in x.items():
        m_ = 1 if i == j else 2
        for g, v in prods[(k, i, j)].items():
            kk = (p + sh(k, i, j), q); tot.setdefault(kk, {}); tot[kk][g] = tot[kk].get(g, 0) + m_ * v * val
    ok_id = all(tot.get(pq, {}).get(g, 0) == Et.get(pq, {}).get(g, 0) for pq in set(tot) | set(Et) for g in set(tot.get(pq, {})) | set(Et.get(pq, {})))
    TSx = ST.bern_T(PS, Fr(0), Fr(1)); TVx = ST.bern_T(QV, v0, v1); ok_psd = True
    for k in Bs:
        n = len(Bs[k])
        for a in range(PS + 1):
            for b in range(QV + 1):
                Mab = [[Fr(0)] * n for _ in range(n)]
                for p in range(PS + 1):
                    for q in range(QV + 1):
                        f = TSx[a][p] * TVx[b][q]
                        if f:
                            for i in range(n):
                                for j in range(i, n): Mab[i][j] += f * x[(k, p, q, i, j)]
                for i in range(n):
                    for j in range(i): Mab[i][j] = Mab[j][i]
                if not SC.ldl_psd(Mab): ok_psd = False
    ok = ok_id and ok_psd
    lo, hi = (Fr(0), h) if edge == 0 else (1 - h, Fr(1))
    print(f"edge strip S in [{lo},{hi}], V in [{v0},{v1}]: identity {ok_id}, Bernstein Gram PSD {ok_psd} -> "
          + (f"CERTIFIED for all {LABEL} PSD B" if ok else "NOT certified") + f"  ({time.time()-t0:.0f}s)", flush=True)
    return ok
if __name__ == "__main__":
    run(int(sys.argv[1]), Fr(sys.argv[2]), Fr(sys.argv[3]), Fr(sys.argv[4]))
