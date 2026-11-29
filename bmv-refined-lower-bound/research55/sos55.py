"""Is E_{5,5}(A, L L^T) a sum of squares in the 6 entries of a real lower-triangular L (A = diag(1,y,z) fixed)?
E is homogeneous of degree 10 in L and invariant under flipping the sign of any column of L, so the Gram
matrix over the 252 degree-5 monomials is block diagonal by column-parity class (8 blocks).
Coefficient matching is one sparse linear system.  Reports max eps with each Gram block >= eps*I."""
import numpy as np, cvxpy as cp, itertools, sys, time, warnings
import scipy.sparse as sp
from math import comb
from fractions import Fraction
import flint
warnings.filterwarnings("ignore")
n = m = 5
COL = [0, 0, 1, 0, 1, 2]          # column of l11,l21,l22,l31,l32,l33
def Dv(xs):
    c = [1.0] + [0.0] * n
    for x in xs:
        for k in range(1, n + 1): c[k] += x * c[k - 1]
    return c[n] / comb(n + m - 1, m - 1) - np.prod(xs) ** (n / m)
ctx = flint.fmpq_mpoly_ctx.get(("l11", "l21", "l22", "l31", "l32", "l33"), "lex")
g6 = ctx.gens()
Lm = [[g6[0], None, None], [g6[1], g6[2], None], [g6[3], g6[4], g6[5]]]
B = [[sum((Lm[i][t] * Lm[j][t] for t in range(3) if Lm[i][t] is not None and Lm[j][t] is not None), 0 * g6[0]) for j in range(3)] for i in range(3)]
def Epoly(a):
    E = 0 * g6[0]
    for w in itertools.product(range(3), repeat=m):
        d = Dv([a[i] for i in w])
        if abs(d) < 1e-300: continue
        term = ctx.from_dict({(0,) * 6: 1})
        for t in range(m): term = term * B[w[t]][w[(t + 1) % m]]
        q = Fraction(d).limit_denominator(10**14)
        E = E + term * flint.fmpq(q.numerator, q.denominator)
    return E
mons = sorted(e for e in itertools.product(range(6), repeat=6) if sum(e) == 5)
def parity(e): return tuple(sum(e[v] for v in range(6) if COL[v] == c) % 2 for c in range(3))
blocks = {}
for e in mons: blocks.setdefault(parity(e), []).append(e)
deg10 = sorted(set(tuple(x + y for x, y in zip(a, b)) for blk in blocks.values() for a in blk for b in blk))
gidx = {g: r for r, g in enumerate(deg10)}
def sos(a):
    E = Epoly(a); dct = {tuple(int(x) for x in k): float(v) for k, v in E.to_dict().items()}
    scale = max(abs(v) for v in dct.values())
    missing = [g for g in dct if g not in gidx and abs(dct[g]) > 1e-12 * scale]
    eps = cp.Variable(); cons = [eps <= 1]; lhs = 0
    for key, blk in blocks.items():
        k = len(blk); Q = cp.Variable((k, k), symmetric=True)
        cons.append(Q - eps * np.eye(k) >> 0)
        rows, cols = [], []
        for i in range(k):
            for j in range(k):
                rows.append(gidx[tuple(x + y for x, y in zip(blk[i], blk[j]))]); cols.append(i + j * k)
        A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(deg10), k * k))
        lhs = lhs + A @ cp.vec(Q, order="F")
    b = np.array([dct.get(g, 0.0) / scale for g in deg10])
    cons.append(lhs == b)
    t0 = time.time(); pr = cp.Problem(cp.Maximize(eps), cons); pr.solve(solver=cp.CLARABEL)
    return pr.status, (None if eps.value is None else float(eps.value)), len(missing), time.time() - t0
if __name__ == "__main__":
    print("blocks:", {k: len(v) for k, v in blocks.items()}, "| degree-10 monomials:", len(deg10), flush=True)
    pts = [(0.5, 0.25), (0.3, 0.1), (0.9, 0.2), (0.5, 0.495), (0.0906, 0.0905), (0.0027, 0.0005)]
    for (y, z) in pts:
        st, ep, miss, dt = sos((1.0, y, z))
        print(f"a=(1,{y},{z}): SDP {st}, max eps = {ep}, unmatched monomials = {miss}  ({dt:.0f}s)", flush=True)
