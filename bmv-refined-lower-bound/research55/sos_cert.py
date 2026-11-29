"""General exact SOS certificate pipeline for E_{5,5}(A, B) >= 0 at one rational A = diag(1,y,z).
B = L L^* with L lower triangular.  Two parametrisations:
  real    : vars (l11,l21,l22,l31,l32,l33),          covers all real PSD B
  complex : vars (l11,l21,l22,u31,v31,l32,l33), l31 = u31 + i v31, l21, l32 real.  Every complex PSD B is
            unitarily diagonal-congruent (B -> D B D^*, which leaves E unchanged) to one of these.
Steps: exact E (Re of the walk expansion) -> symmetry blocks -> facial reduction (zero set of E = {B diagonal},
Newton polytope) -> SDP (max eps) -> rational rounding + exact projection -> exact LDL^T."""
import itertools, random, sys, time, pickle
from fractions import Fraction as Fr
import numpy as np, cvxpy as cp, scipy.sparse as sp, flint
from scipy.optimize import linprog
from gmpy2 import mpq
def Dex(xs):
    c = [Fr(1)] + [Fr(0)] * 5
    for x in xs:
        for k in range(1, 6): c[k] += x * c[k - 1]
    p = Fr(1)
    for x in xs: p *= x
    return c[5] / 126 - p
class Model:
    def __init__(self, kind):
        self.kind = kind
        if kind == "real":
            self.vars = ("l11", "l21", "l22", "l31", "l32", "l33")
            self.groups = [[0, 1, 3], [2, 4], [5]]                 # column-sign classes
        else:
            self.vars = ("l11", "l21", "l22", "u31", "v31", "l32", "l33")
            self.groups = [[0, 1, 3, 4], [2, 5], [6], [4]]         # column signs + conjugation (v31 -> -v31)
        self.nv = len(self.vars)
        self.ctx = flint.fmpq_mpoly_ctx.get(self.vars, "lex")
    def B(self):
        g = self.ctx.gens(); z = 0 * g[0]
        if self.kind == "real":
            l11, l21, l22, l31, l32, l33 = g; L = [[(l11, z), (z, z), (z, z)], [(l21, z), (l22, z), (z, z)], [(l31, z), (l32, z), (l33, z)]]
        else:
            l11, l21, l22, u31, v31, l32, l33 = g; L = [[(l11, z), (z, z), (z, z)], [(l21, z), (l22, z), (z, z)], [(u31, v31), (l32, z), (l33, z)]]
        # B = L L^*: B_ij = sum_t L_it conj(L_jt)
        B = [[None] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                re = z; im = z
                for t in range(3):
                    (a, b), (c, d) = L[i][t], L[j][t]          # (a+ib)(c-id) = ac+bd + i(bc-ad)
                    re = re + a * c + b * d; im = im + b * c - a * d
                B[i][j] = (re, im)
        return B
    def E(self, a):
        B = self.B(); one = self.ctx.from_dict({(0,) * self.nv: 1}); E = 0 * one
        for w in itertools.product(range(3), repeat=5):
            d = Dex([a[i] for i in w])
            if d == 0: continue
            re, im = one, 0 * one
            for t in range(5):
                br, bi = B[w[t]][w[(t + 1) % 5]]; re, im = re * br - im * bi, re * bi + im * br
            E = E + re * flint.fmpq(d.numerator, d.denominator)
        return {tuple(int(x) for x in k): Fr(int(flint.fmpq(v).p), int(flint.fmpq(v).q)) for k, v in E.to_dict().items()}
    def zero_points(self, N, seed=0):
        rnd = random.Random(seed); R = lambda: Fr(rnd.randint(-40, 40), rnd.randint(1, 9))
        pts = []
        for _ in range(N):
            if self.kind == "real":
                pts.append((R(), 0, R(), 0, 0, R())); pts.append((R(), 0, 0, 0, R(), R()))
                l21, l22, l31 = R(), R(), R()
                while l22 == 0: l22 = R()
                pts.append((0, l21, l22, l31, -l21 * l31 / l22, R()))
            else:   # l11!=0: l21=l31=0 and l32*l22=0 ;  l11=0: v31*l21=0 and u31*l21+l32*l22=0
                pts.append((R(), 0, R(), 0, 0, 0, R())); pts.append((R(), 0, 0, 0, 0, R(), R()))
                pts.append((0, 0, R(), R(), R(), 0, R())); pts.append((0, 0, 0, R(), R(), R(), R()))
                l21, l22, u31 = R(), R(), R()
                while l22 == 0: l22 = R()
                pts.append((0, l21, l22, u31, 0, -u31 * l21 / l22, R()))
        return pts
def mono_val(e, p):
    v = Fr(1)
    for x, k in zip(p, e): v *= Fr(x) ** k
    return v
def nullspace_exact(rows):
    k = len(rows[0]); M = flint.fmpq_mat(len(rows), k, [flint.fmpq(Fr(x).numerator, Fr(x).denominator) for r in rows for x in r])
    R, rank = M.rref(); piv = []; r = 0
    for c in range(k):
        if r < rank and R[r, c] != 0: piv.append(c); r += 1
    basis = []
    for f in (c for c in range(k) if c not in piv):
        v = [Fr(0)] * k; v[f] = Fr(1)
        for i, pc in enumerate(piv):
            q = flint.fmpq(R[i, f]); v[pc] = -Fr(int(q.p), int(q.q))
        basis.append(v)
    return basis
def build(model, a, verbose=True):
    t0 = time.time(); coef = model.E(a)
    mons = sorted(e for e in itertools.product(range(6), repeat=model.nv) if sum(e) == 5)
    P = np.array([list(e) for e in coef], float)
    A_eq = np.vstack([P.T, np.ones(len(P))])
    keep = [m for m in mons if linprog(np.zeros(len(P)), A_eq=A_eq, b_eq=np.concatenate([2 * np.array(m, float), [1.0]]),
                                        bounds=(0, None), method="highs").status == 0]
    cls = lambda e: tuple(sum(e[v] for v in grp) % 2 for grp in model.groups)
    blocks = {}
    for e in keep: blocks.setdefault(cls(e), []).append(e)
    pts = model.zero_points(60); red = {}
    for key, blk in blocks.items():
        basis = nullspace_exact([[mono_val(e, p) for e in blk] for p in pts])
        if basis: red[key] = (blk, basis)
    if verbose:
        print(f"[{model.kind}] a={tuple(str(x) for x in a)}: E has {len(coef)} terms; Newton keeps {len(keep)}/{len(mons)} "
              f"monomials; blocks (Newton -> +zero set): " + ", ".join(f"{len(b)}->{len(v)}" for b, v in
              [(blocks[k], red.get(k, (None, []))[1]) for k in blocks]) + f"  ({time.time()-t0:.0f}s)", flush=True)
    return coef, red
def solve_sdp(coef, red):
    keys = list(red); deg = sorted(set(tuple(x + y for x, y in zip(p, q)) for k in keys for p in red[k][0] for q in red[k][0]) | set(coef))
    gidx = {g: r for r, g in enumerate(deg)}; scale = float(max(abs(v) for v in coef.values()))
    eps = cp.Variable(); cons = [eps <= 1]; lhs = 0; Gs = {}
    for k in keys:
        blk, basis = red[k]; Nb = np.array([[float(x) for x in v] for v in basis]).T; kk, r = Nb.shape
        G = cp.Variable((r, r), symmetric=True); Gs[k] = G; cons.append(G - eps * np.eye(r) >> 0)
        rows, cols = zip(*[(gidx[tuple(x + y for x, y in zip(blk[i], blk[j]))], i + j * kk) for i in range(kk) for j in range(kk)])
        Pm = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(deg), kk * kk))
        lhs = lhs + Pm @ cp.vec(Nb @ G @ Nb.T, order="F")
    cons.append(lhs == np.array([float(coef.get(g, 0)) / scale for g in deg]))
    pr = cp.Problem(cp.Maximize(eps), cons); pr.solve(solver=cp.CLARABEL)
    return float(eps.value), {k: G.value * scale for k, G in Gs.items()}
def mul(p, q):
    out = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            e = tuple(x + y for x, y in zip(e1, e2)); out[e] = out.get(e, 0) + c1 * c2
    return out
def ldl_psd(G):
    n = len(G); A = [[mpq(G[i][j].numerator, G[i][j].denominator) for j in range(n)] for i in range(n)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: A[i][i])
        if p != k:
            A[k], A[p] = A[p], A[k]
            for r in A: r[k], r[p] = r[p], r[k]
        d = A[k][k]
        if d < 0: return False
        if d == 0:
            if any(A[i][k] != 0 for i in range(k + 1, n)): return False
            continue
        for i in range(k + 1, n):
            f = A[i][k] / d
            if f != 0:
                for j in range(k + 1, n): A[i][j] -= f * A[k][j]
    return True
def certify(coef, red, Gnum, D=10**9):
    keys = list(red); polys = {k: [{e: c for e, c in zip(red[k][0], v) if c != 0} for v in red[k][1]] for k in keys}
    cols = [(k, i, j) for k in keys for i in range(len(polys[k])) for j in range(i, len(polys[k]))]
    prods = {}
    for (k, i, j) in cols:
        p = mul(polys[k][i], polys[k][j]); prods[(k, i, j)] = {e: (2 * c if i != j else c) for e, c in p.items()}
    g0 = {c: Fr(round(float(Gnum[c[0]][c[1], c[2]]) * D), D) for c in cols}
    mons10 = sorted(set(e for p in prods.values() for e in p) | set(coef))
    resid = {e: coef.get(e, Fr(0)) for e in mons10}
    for c, val in g0.items():
        if val:
            for e, w in prods[c].items(): resid[e] -= w * val
    Arows = {e: {} for e in mons10}
    for ci, c in enumerate(cols):
        for e, w in prods[c].items(): Arows[e][ci] = w
    if any(resid[e] != 0 and not Arows[e] for e in mons10): return False, "unreachable monomial"
    eqs = [e for e in mons10 if Arows[e]]; n = len(eqs)
    M = flint.fmpq_mat(n, n); rhs = flint.fmpq_mat(n, 1)
    for p_, ep in enumerate(eqs):
        rhs[p_, 0] = flint.fmpq(resid[ep].numerator, resid[ep].denominator)
        for q_ in range(p_, n):
            s = sum(w * Arows[eqs[q_]].get(ci, 0) for ci, w in Arows[ep].items())
            if s: M[p_, q_] = flint.fmpq(s.numerator, s.denominator); M[q_, p_] = M[p_, q_]
    R, rank = M.rref(); piv = []; r_ = 0
    for c_ in range(n):
        if r_ < rank and R[r_, c_] != 0: piv.append(c_); r_ += 1
    MS = flint.fmpq_mat(rank, rank); rS = flint.fmpq_mat(rank, 1)
    for u, pu in enumerate(piv):
        rS[u, 0] = rhs[pu, 0]
        for v, pv in enumerate(piv): MS[u, v] = M[pu, pv]
    y = MS.solve(rS); yv = {e: Fr(0) for e in eqs}
    for u, pu in enumerate(piv): yv[eqs[pu]] = Fr(int(flint.fmpq(y[u, 0]).p), int(flint.fmpq(y[u, 0]).q))
    g = {c: g0[c] + sum(w * yv[e] for e, w in prods[c].items()) for c in cols}
    check = {e: Fr(0) for e in mons10}
    for c, val in g.items():
        for e, w in prods[c].items(): check[e] += w * val
    if not all(check[e] == coef.get(e, Fr(0)) for e in mons10): return False, "identity fails"
    for k in keys:
        r = len(polys[k]); G = [[Fr(0)] * r for _ in range(r)]
        for i in range(r):
            for j in range(i, r): G[i][j] = G[j][i] = g[(k, i, j)]
        if not ldl_psd(G): return False, f"block {k} not PSD"
    return True, {"gram": g, "polys": polys}
def run(kind, a):
    t0 = time.time(); model = Model(kind); coef, red = build(model, a)
    eps, Gnum = solve_sdp(coef, red)
    ok, info = certify(coef, red, Gnum)
    print(f"[{kind}] a={tuple(str(x) for x in a)}: SDP margin {eps:+.3e}; exact certificate: "
          f"{'CERTIFIED  E_{5,5}(A,B) >= 0 for all ' + kind + ' PSD B' if ok else 'FAILED (' + str(info) + ')'}  ({time.time()-t0:.0f}s)", flush=True)
    return ok, info
if __name__ == "__main__":
    kind = sys.argv[1]; a = (Fr(1), Fr(sys.argv[2]), Fr(sys.argv[3]))
    ok, info = run(kind, a)
    if ok: pickle.dump({"kind": kind, "a": a, **info}, open(f"cert_{kind}_{sys.argv[2]}_{sys.argv[3]}.pkl".replace("/", "-"), "wb"))
