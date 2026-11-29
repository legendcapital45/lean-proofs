"""Exact SOS certificate for E_{5,5}(A, L L^T) >= 0 at one rational A (real B), from newton_point.py's SDP:
round each Gram block to rationals, project exactly onto  sum_b N_b G_b N_b^T == E  (minimum-norm correction,
solved over Q), then verify every G_b is positive semidefinite by exact LDL^T.  Prints a one-line verdict."""
import sys, time, pickle, itertools
from fractions import Fraction as Fr
import numpy as np, flint
from gmpy2 import mpq
import exact_point as X
def rat(x, D=10**9): return Fr(round(x * D), D)
def poly_of(vec, blk):                      # vector in monomial basis of a block -> dict
    return {e: c for e, c in zip(blk, vec) if c != 0}
def mul(p, q):
    out = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            e = tuple(x + y for x, y in zip(e1, e2)); out[e] = out.get(e, 0) + c1 * c2
    return out
def ldl_psd(G):
    """exact LDL^T with symmetric pivoting on rationals; True iff G is PSD"""
    n = len(G); A = [[mpq(G[i][j].numerator, G[i][j].denominator) for j in range(n)] for i in range(n)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: A[i][i])          # largest remaining diagonal
        if p != k:
            A[k], A[p] = A[p], A[k]
            for r in A: r[k], r[p] = r[p], r[k]
        d = A[k][k]
        if d < 0: return False, k
        if d == 0:
            if any(A[i][k] != 0 for i in range(k + 1, n)): return False, k
            continue
        for i in range(k + 1, n):
            f = A[i][k] / d
            if f != 0:
                for j in range(k + 1, n): A[i][j] -= f * A[k][j]
    return True, n
def main(pkl):
    t0 = time.time(); d = pickle.load(open(pkl, "rb")); a = d["a"]; red = d["red"]; scale = d["scale"]
    coef = X.E_coeffs(a)
    keys = [k for k in X.blocks if red.get(k)]
    # basis polynomials per block
    polys = {k: [poly_of(v, X.blocks[k]) for v in red[k]] for k in keys}
    # unknowns: (k,i,j) i<=j ; columns of the linear map A
    cols = [(k, i, j) for k in keys for i in range(len(red[k])) for j in range(i, len(red[k]))]
    prods = {}
    for (k, i, j) in cols:
        p = mul(polys[k][i], polys[k][j])
        if i != j: p = {e: 2 * c for e, c in p.items()}
        prods[(k, i, j)] = p
    mons10 = sorted(set(e for p in prods.values() for e in p) | set(coef))
    row = {e: r for r, e in enumerate(mons10)}
    # rounded Gram (unscaled back to E's units)
    g0 = {c: rat(float(d["G"][c[0]][c[1], c[2]]) * scale) for c in cols}
    resid = {e: coef.get(e, Fr(0)) for e in mons10}
    for c, val in g0.items():
        if val != 0:
            for e, w in prods[c].items(): resid[e] -= w * val
    maxres = max(abs(v) for v in resid.values())
    print(f"rounded: {len(cols)} Gram unknowns, {len(mons10)} coefficient equations, max residual {float(maxres):.2e}", flush=True)
    # min-norm exact correction: dg = A^T y, (A A^T) y = resid   (restricted to equations that appear)
    Arows = {e: {} for e in mons10}
    for ci, c in enumerate(cols):
        for e, w in prods[c].items(): Arows[e][ci] = w
    eqs = [e for e in mons10 if Arows[e]]
    assert all(resid[e] == 0 for e in mons10 if not Arows[e]), "residual on a monomial no square can reach"
    n = len(eqs); M = flint.fmpq_mat(n, n); rhs = flint.fmpq_mat(n, 1)
    for p_, ep in enumerate(eqs):
        rhs[p_, 0] = flint.fmpq(resid[ep].numerator, resid[ep].denominator)
        for q_, eq in enumerate(eqs[p_:], start=p_):
            s = sum(w * Arows[eq].get(ci, 0) for ci, w in Arows[ep].items())
            if s != 0:
                M[p_, q_] = flint.fmpq(s.numerator, s.denominator); M[q_, p_] = M[p_, q_]
    t1 = time.time(); R, rank = M.rref()
    piv = []; r_ = 0
    for c_ in range(n):
        if r_ < rank and R[r_, c_] != 0: piv.append(c_); r_ += 1
    MS = flint.fmpq_mat(rank, rank); rS = flint.fmpq_mat(rank, 1)
    for u, pu in enumerate(piv):
        rS[u, 0] = rhs[pu, 0]
        for v, pv in enumerate(piv): MS[u, v] = M[pu, pv]
    y = MS.solve(rS)
    print(f"normal equations: rank {rank} of {n}; exact solve {time.time()-t1:.0f}s", flush=True)
    yv = {e: Fr(0) for e in eqs}
    for u, pu in enumerate(piv): yv[eqs[pu]] = Fr(int(flint.fmpq(y[u, 0]).p), int(flint.fmpq(y[u, 0]).q))
    g = dict(g0)
    for ci, c in enumerate(cols):
        corr = sum(w * yv[e] for e, w in prods[c].items())
        g[c] = g0[c] + corr
    # exact identity check
    check = {e: Fr(0) for e in mons10}
    for c, val in g.items():
        for e, w in prods[c].items(): check[e] += w * val
    exact = all(check[e] == coef.get(e, Fr(0)) for e in mons10)
    print(f"identity  sum_b z^T G_b z == E  holds exactly: {exact}", flush=True)
    ok_all = exact
    for k in keys:
        r = len(red[k]); G = [[Fr(0)] * r for _ in range(r)]
        for i in range(r):
            for j in range(i, r): G[i][j] = G[j][i] = g[(k, i, j)]
        ok, _ = ldl_psd(G); ok_all &= ok
        print(f"   block {k}: {r}x{r} Gram matrix PSD (exact LDL^T): {ok}", flush=True)
    verdict = "CERTIFIED: E_{5,5}(A,B) >= 0 for all real PSD B" if ok_all else "NOT certified"
    print(f"A = diag{tuple(str(x) for x in a)}: {verdict}  ({time.time()-t0:.0f}s)", flush=True)
    pickle.dump({"a": a, "red": red, "gram": g, "cols": cols}, open(pkl.replace("newton_point", "certificate"), "wb"))
if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "newton_point_1-2_1-4.pkl")
