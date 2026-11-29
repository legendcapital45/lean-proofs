"""Step 1 toward an exact SOS certificate of E_{5,5} >= 0 at a fixed A = diag(1, y, z), real B = L L^T.
Facial reduction: every square must vanish on Z = {L lower-triangular : L L^T diagonal}
  Z1: L diagonal;  Z2: l21 = l31 = l22 = 0;  Z3: l11 = 0 and l21 l31 + l22 l32 = 0.
V_b = degree-5 forms in parity block b vanishing on Z (exact nullspace).  Then maximise eps with
G_b - eps I >= 0 and sum_b N_b G_b N_b^T matching E's coefficients.  eps > 0 means strictly feasible."""
import itertools, random, sys, time, pickle
from fractions import Fraction as Fr
from math import comb
import numpy as np, cvxpy as cp, scipy.sparse as sp
import flint
VARS = ("l11", "l21", "l22", "l31", "l32", "l33"); COL = [0, 0, 1, 0, 1, 2]
def h(xs, n):
    c = [Fr(1)] + [Fr(0)] * n
    for x in xs:
        for k in range(1, n + 1): c[k] += x * c[k - 1]
    return c[n]
def Dex(xs):                      # exact Delta_5 for m = 5: h5/126 - prod
    p = Fr(1)
    for x in xs: p *= x
    return h(xs, 5) / 126 - p
def E_coeffs(a):
    ctx = flint.fmpq_mpoly_ctx.get(VARS, "lex"); g = ctx.gens()
    Lm = [[g[0], None, None], [g[1], g[2], None], [g[3], g[4], g[5]]]
    B = [[sum((Lm[i][t] * Lm[j][t] for t in range(3) if Lm[i][t] is not None and Lm[j][t] is not None), 0 * g[0]) for j in range(3)] for i in range(3)]
    E = 0 * g[0]
    for w in itertools.product(range(3), repeat=5):
        d = Dex([a[i] for i in w])
        if d == 0: continue
        term = ctx.from_dict({(0,) * 6: 1})
        for t in range(5): term = term * B[w[t]][w[(t + 1) % 5]]
        E = E + term * flint.fmpq(d.numerator, d.denominator)
    return {tuple(int(x) for x in k): Fr(int(flint.fmpq(v).p), int(flint.fmpq(v).q)) for k, v in E.to_dict().items()}
mons = sorted(e for e in itertools.product(range(6), repeat=6) if sum(e) == 5)
def parity(e): return tuple(sum(e[v] for v in range(6) if COL[v] == c) % 2 for c in range(3))
blocks = {}
for e in mons: blocks.setdefault(parity(e), []).append(e)
def zero_points(N, seed=0):
    rnd = random.Random(seed); R = lambda: Fr(rnd.randint(-40, 40), rnd.randint(1, 9))
    pts = []
    for _ in range(N):
        pts.append((R(), 0, R(), 0, 0, R()))                     # Z1
        pts.append((R(), 0, 0, 0, R(), R()))                     # Z2
        l21, l22, l31 = R(), R(), R()
        while l22 == 0: l22 = R()
        pts.append((0, l21, l22, l31, -l21 * l31 / l22, R()))   # Z3
    return pts
def mono_val(e, p):
    v = Fr(1)
    for x, k in zip(p, e): v *= Fr(x) ** k
    return v
def nullspace_exact(rows):
    """rows: list of lists of Fractions; returns basis (list of Fraction vectors) of {x : rows x = 0}"""
    k = len(rows[0]); M = flint.fmpq_mat(len(rows), k, [flint.fmpq(Fr(x).numerator, Fr(x).denominator) for r in rows for x in r])
    R, rank = M.rref()
    piv = []; r = 0
    for c in range(k):
        if r < rank and R[r, c] != 0: piv.append(c); r += 1
    free = [c for c in range(k) if c not in piv]; basis = []
    for f in free:
        v = [Fr(0)] * k; v[f] = Fr(1)
        for i, pc in enumerate(piv):
            q = flint.fmpq(R[i, f]); v[pc] = -Fr(int(q.p), int(q.q))
        basis.append(v)
    return basis
def reduce_blocks():
    pts = zero_points(60)
    red = {}
    for key, blk in blocks.items():
        rows = [[mono_val(e, p) for e in blk] for p in pts]
        red[key] = nullspace_exact(rows)
    return red
def sdp(coef, red):
    deg10 = sorted(set(tuple(x + y for x, y in zip(a, b)) for blk in blocks.values() for a in blk for b in blk))
    gidx = {g: r for r, g in enumerate(deg10)}
    scale = float(max(abs(v) for v in coef.values()))
    eps = cp.Variable(); cons = [eps <= 1]; lhs = 0; Gs = {}
    for key, blk in blocks.items():
        Nb = np.array([[float(x) for x in v] for v in red[key]]).T      # k x r
        if Nb.size == 0: continue
        k, r = Nb.shape; G = cp.Variable((r, r), symmetric=True); Gs[key] = G
        cons.append(G - eps * np.eye(r) >> 0)
        # monomial Gram Qm = Nb G Nb^T ; coefficient map via sparse pair matrix
        rows, cols = [], []
        for i in range(k):
            for j in range(k):
                rows.append(gidx[tuple(x + y for x, y in zip(blk[i], blk[j]))]); cols.append(i + j * k)
        Pm = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(deg10), k * k))
        Qm = Nb @ G @ Nb.T
        lhs = lhs + Pm @ cp.vec(Qm, order="F")
    b = np.array([float(coef.get(g, 0)) / scale for g in deg10])
    missing = [g for g in coef if g not in gidx and coef[g] != 0]
    pr = cp.Problem(cp.Maximize(eps), cons + [lhs == b]); pr.solve(solver=cp.CLARABEL)
    return pr.status, float(eps.value), {k: v.value for k, v in Gs.items()}, scale, missing
if __name__ == "__main__":
    a = (Fr(1), Fr(1, 2), Fr(1, 4)) if len(sys.argv) < 3 else (Fr(1), Fr(sys.argv[1]), Fr(sys.argv[2]))
    t0 = time.time(); coef = E_coeffs(a); print(f"E: {len(coef)} monomials ({time.time()-t0:.1f}s)", flush=True)
    red = reduce_blocks()
    print("block sizes  full -> reduced:", {k: f"{len(blocks[k])}->{len(v)}" for k, v in red.items()}, flush=True)
    st, ep, Gs, scale, missing = sdp(coef, red)
    print(f"a={tuple(str(x) for x in a)}: SDP {st}, max eps = {ep:+.4e}, monomials outside basis = {len(missing)}  ({time.time()-t0:.0f}s)", flush=True)
    pickle.dump({"a": a, "red": red, "G": Gs, "scale": scale, "eps": ep}, open(f"exact_point_{a[1]}_{a[2]}.pkl".replace("/", "-"), "wb"))
