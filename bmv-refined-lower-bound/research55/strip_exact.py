"""Exact edge-strip certificate near y = z (real B) on S in [0,h], V in [v0,v1]:
SCS solve of strip2's SDP -> round every G_{b,p,q} to rationals -> exact projection onto the identity, one
independent (P,Q) group at a time -> exact Bernstein coefficient matrices on [0,1]x[v0,v1] -> exact LDL^T.
If every check passes: E_{5,5}(A,B) >= 0 for all real PSD B whenever (S,V) lies in the box."""
import sys, time, json, numpy as np, cvxpy as cp
from fractions import Fraction as Fr
import flint
import strip as ST, strip2 as S2, sos_cert as SC
PS, QV = ST.PS, ST.QV
def exact_strip(h, v0, v1, D=10**6):
    t0 = time.time(); model = SC.Model("real"); bases, Eco = ST.setup(model)
    pr, G, eps, scale, neq = S2.build(bases, Eco, h, v0, v1)
    pr.solve(solver=cp.SCS, max_iters=40000, eps_abs=1e-9, eps_rel=1e-9)
    print(f"  SCS {pr.status}, margin {eps.value:.4e}  ({time.time()-t0:.0f}s)", flush=True)
    # exact basis (W1 scaled by h) and products
    Bs = {k: w0 + [{e: c * h for e, c in p.items()} for p in w1] for k, (w0, w1) in bases.items()}
    n0s = {k: len(w0) for k, (w0, w1) in bases.items()}
    def shift(k, i, j): return 2 - ((1 if i < n0s[k] else 0) + (1 if j < n0s[k] else 0))
    prods = {(k, i, j): ST.poly_mul(Bs[k][i], Bs[k][j]) for k in Bs for i in range(len(Bs[k])) for j in range(i, len(Bs[k]))}
    Ech = {(p, q): {g: v * h ** p for g, v in d.items()} for (p, q), d in Eco.items()}
    # rounded Gram entries: x[(k,p,q,i,j)]
    x = {}
    for (k, p, q), Gv in G.items():
        M = Gv.value * scale; n = M.shape[0]
        for i in range(n):
            for j in range(i, n): x[(k, p, q, i, j)] = Fr(round(M[i, j] * D), D)
    # exact projection per group (P,Q): unknowns (k,p,q,i,j) with p + shift(k,i,j) = P, q = Q
    groups = {}
    for key in x:
        k, p, q, i, j = key; groups.setdefault((p + shift(k, i, j), q), []).append(key)
    for (P, Q), keys in groups.items():
        target = dict(Ech.get((P, Q), {}))
        cur = {}
        for key in keys:
            k, p, q, i, j = key; mult = 1 if i == j else 2
            for g, v in prods[(k, i, j)].items(): cur[g] = cur.get(g, 0) + mult * v * x[key]
        res = {g: target.get(g, 0) - cur.get(g, 0) for g in set(target) | set(cur)}
        rows = sorted(g for g in res); ridx = {g: r for r, g in enumerate(rows)}
        cols = {}
        for key in keys:
            k, p, q, i, j = key; mult = 1 if i == j else 2
            cols[key] = {ridx[g]: mult * v for g, v in prods[(k, i, j)].items() if g in ridx}
        if all(v == 0 for v in res.values()): continue
        # normal equations A A^T y = res on independent rows
        nr = len(rows); AAT = {}
        for key, col in cols.items():
            items = list(col.items())
            for a, va in items:
                for b, vb in items: AAT[(a, b)] = AAT.get((a, b), 0) + va * vb
        M = flint.fmpq_mat(nr, nr)
        for (a, b), v in AAT.items(): M[a, b] = flint.fmpq(v.numerator, v.denominator)
        R, rank = M.rref(); piv = []; rr = 0
        for c_ in range(nr):
            if rr < rank and R[rr, c_] != 0: piv.append(c_); rr += 1
        MS = flint.fmpq_mat(rank, rank); rS = flint.fmpq_mat(rank, 1)
        for u, pu in enumerate(piv):
            rv = res[rows[pu]]; rS[u, 0] = flint.fmpq(rv.numerator, rv.denominator)
            for w_, pw in enumerate(piv): MS[u, w_] = M[pu, pw]
        yv = MS.solve(rS); y = {piv[u]: Fr(int(flint.fmpq(yv[u, 0]).p), int(flint.fmpq(yv[u, 0]).q)) for u in range(rank)}
        for key, col in cols.items():
            x[key] += sum(v * y.get(r, 0) for r, v in col.items())
    # exact identity check
    tot = {}
    for (k, p, q, i, j), val in x.items():
        sh = shift(k, i, j); mult = 1 if i == j else 2
        for g, v in prods[(k, i, j)].items():
            kk = (p + sh, q); tot.setdefault(kk, {}); tot[kk][g] = tot[kk].get(g, 0) + mult * v * val
    ok_id = all(tot.get(pq, {}).get(g, 0) == Ech.get(pq, {}).get(g, 0) for pq in set(tot) | set(Ech) for g in set(tot.get(pq, {})) | set(Ech.get(pq, {})))
    print(f"  exact identity E(hs,V)/V^2 == z~^T G~(s,V) z~ : {ok_id}  ({time.time()-t0:.0f}s)", flush=True)
    # exact Bernstein coefficient matrices and LDL^T
    TS = ST.bern_T(PS, Fr(0), Fr(1)); TV = ST.bern_T(QV, v0, v1); ok_psd = True; nchk = 0
    for k in Bs:
        n = len(Bs[k])
        for a in range(PS + 1):
            for b in range(QV + 1):
                Mab = [[Fr(0)] * n for _ in range(n)]
                for p in range(PS + 1):
                    for q in range(QV + 1):
                        f = TS[a][p] * TV[b][q]
                        if f == 0: continue
                        for i in range(n):
                            for j in range(i, n):
                                Mab[i][j] += f * x[(k, p, q, i, j)]
                for i in range(n):
                    for j in range(i): Mab[i][j] = Mab[j][i]
                nchk += 1
                if not SC.ldl_psd(Mab): ok_psd = False; print(f"  NOT PSD: block {k}, Bernstein index ({a},{b})", flush=True)
    print(f"  {nchk} exact Bernstein Gram matrices PSD: {ok_psd}  ({time.time()-t0:.0f}s)", flush=True)
    ok = ok_id and ok_psd
    print(f"strip S in [0,{h}], V in [{v0},{v1}]: " + ("CERTIFIED  E_{5,5} >= 0 for all real PSD B" if ok else "NOT certified"), flush=True)
    return ok
if __name__ == "__main__":
    exact_strip(Fr(sys.argv[1]), Fr(sys.argv[2]), Fr(sys.argv[3]))
