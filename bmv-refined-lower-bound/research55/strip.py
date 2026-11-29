"""Edge-strip certificate for E_{5,5} near the edge y = z (S -> 0), real B.
Basis per parity block: W0 = explicit edge squares (exact), W1 = rational complement of W0 in the generic face.
z~ = (W0, S*W1).  Unknown: polynomial Gram G~_b(S,V) = sum_{p<=5,q<=3} S^p V^q G_{b,p,q}.
Identity: E(S,V,L)/V^2 == sum_b z~^T G~_b z~  (split by S^p V^q).  PSD on the box via Bernstein coefficient
matrices >= eps I.  Numerical SDP here; exact rounding in strip_exact.py."""
import sys, time, itertools as it, numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
from math import comb
import flint, boxes, sos_cert as SC, boxcert as BC, blowup_test as BT
PS, QV = 5, 3
def poly_mul(p, q):
    out = {}
    for e1, c1 in p.items():
        for e2, c2 in q.items():
            e = tuple(a + b for a, b in zip(e1, e2)); out[e] = out.get(e, 0) + c1 * c2
    return out
def setup(model):
    W = boxes.W_polys(model); Dh = boxes.Dhat_polys()
    gen = BC.facial(model, boxes.E_of({c: SC.Dex([{0: Fr(1), 1: Fr(3, 5), 2: Fr(1, 2)}[i] for i in c]) for c in boxes.classes}, W), {})
    cls = lambda e: tuple(sum(e[v] for v in grp) % 2 for grp in model.groups)
    bases = {}
    for k, (blk, basis) in gen.items():
        w0_all = [p for p in BT.W0 if cls(next(iter(p))) == k]
        face = [{e: c for e, c in zip(blk, v) if c != 0} for v in basis]
        # greedy rational complement of span(w0) inside span(face)
        def rank(vecs):
            if not vecs: return 0
            mons = sorted(set(e for v in vecs for e in v)); M = flint.fmpq_mat(len(vecs), len(mons))
            for i, v in enumerate(vecs):
                for j, e in enumerate(mons):
                    if e in v: M[i, j] = flint.fmpq(v[e].numerator, v[e].denominator)
            return M.rank()
        w0 = []; r0 = 0
        for p_ in w0_all:                      # independent subset of the edge squares
            if rank(w0 + [p_]) > r0: w0.append(p_); r0 += 1
        chosen = list(w0); w1 = []
        r = rank(chosen)
        for f in face:
            if rank(chosen + [f]) > r: chosen.append(f); w1.append(f); r += 1
        bases[k] = (w0, w1)
    # E coefficients by (p,q): E/V^2 = sum_c Dh_c(S,V) W_c
    Eco = {}
    for c, dh in Dh.items():
        wd = {tuple(int(x) for x in kk): Fr(int(flint.fmpq(v).p), int(flint.fmpq(v).q)) for kk, v in W[c].to_dict().items()}
        for (p, q), co in dh.to_dict().items():
            co = flint.fmpq(co); cf = Fr(int(co.p), int(co.q))
            tgt = Eco.setdefault((int(p), int(q)), {})
            for g, wv in wd.items(): tgt[g] = tgt.get(g, 0) + cf * wv
    return bases, Eco
def bern_T(deg, a, b):
    """matrix T with Bernstein coefficients = T @ power coefficients, on [a,b] (Fractions)"""
    T = [[Fr(0)] * (deg + 1) for _ in range(deg + 1)]
    for p in range(deg + 1):
        # power basis t^p with t = a + (b-a) u ; expand then convert to Bernstein in u
        pc = [Fr(0)] * (deg + 1)
        for i in range(p + 1): pc[i] = Fr(comb(p, i)) * a ** (p - i) * (b - a) ** i
        for k in range(deg + 1): T[k][p] = sum(Fr(comb(k, i), comb(deg, i)) * pc[i] for i in range(k + 1))
    return T
def build_sdp(bases, Eco, box):
    s0, s1, v0, v1 = box
    TS = np.array(bern_T(PS, s0, s1), float); TV = np.array(bern_T(QV, v0, v1), float)
    allg = sorted(set(g for d in Eco.values() for g in d))
    prods = {}
    for k, (w0, w1) in bases.items():
        B = w0 + w1; n0 = len(w0); n = len(B)
        for i in range(n):
            for j in range(i, n):
                s = (1 if i < n0 else 0) + (1 if j < n0 else 0); shift = 2 - s      # 0 for W0xW0, 1 for W0xW1, 2 for W1xW1
                prods[(k, i, j)] = (shift, poly_mul(B[i], B[j]))
                for g in prods[(k, i, j)][1]:
                    if g not in allg: allg.append(g)
    gidx = {g: r for r, g in enumerate(sorted(set(allg)))}; NG = len(gidx)
    scale = float(max(abs(v) for d in Eco.values() for v in d.values()))
    G = {(k, p, q): cp.Variable((len(bases[k][0]) + len(bases[k][1]),) * 2, symmetric=True) for k in bases for p in range(PS + 1) for q in range(QV + 1)}
    eps = cp.Variable(); cons = [eps <= 1]
    # identity, grouped by (P, Q) = S^P V^Q
    for P in range(PS + 3):
        for Q in range(QV + 1):
            expr = 0; used = False
            for k, (w0, w1) in bases.items():
                n = len(w0) + len(w1); rows = {0: [], 1: [], 2: []}
                for (kk, i, j), (shift, pr) in prods.items():
                    if kk != k: continue
                    for g, val in pr.items():
                        rows[shift].append((gidx[g], i * n + j, float(val) * (1 if i == j else 2)))
                for shift in (0, 1, 2):
                    p = P - shift
                    if 0 <= p <= PS and rows[shift]:
                        r_, c_, v_ = zip(*rows[shift]); Am = sp.csr_matrix((v_, (r_, c_)), shape=(NG, n * n))
                        expr = expr + Am @ cp.vec(G[(k, p, Q)], order="C"); used = True
            target = np.zeros(NG)
            for g, val in Eco.get((P, Q), {}).items(): target[gidx[g]] = float(val) / scale
            if used: cons.append(expr == target)
            elif np.any(target): raise ValueError("unreachable coefficient group")
    # PSD via Bernstein coefficient matrices
    for k, (w0, w1) in bases.items():
        n = len(w0) + len(w1)
        for a in range(PS + 1):
            for b in range(QV + 1):
                Bab = sum(TS[a, p] * TV[b, q] * G[(k, p, q)] for p in range(PS + 1) for q in range(QV + 1))
                cons.append(Bab - eps * np.eye(n) >> 0)
    return cp.Problem(cp.Maximize(eps), cons), G, eps, scale, prods, gidx
if __name__ == "__main__":
    box = tuple(Fr(x) for x in sys.argv[1:5]) if len(sys.argv) > 4 else (Fr(0), Fr(1, 32), Fr(0), Fr(1, 2))
    t0 = time.time(); model = SC.Model("real"); bases, Eco = setup(model)
    print("blocks (dim W0, dim W1):", {k: (len(a), len(b)) for k, (a, b) in bases.items()}, f"({time.time()-t0:.0f}s)", flush=True)
    pr, G, eps, scale, prods, gidx = build_sdp(bases, Eco, box)
    print(f"SDP built ({time.time()-t0:.0f}s); solving...", flush=True)
    pr.solve(solver=cp.CLARABEL)
    print(f"box S[{box[0]},{box[1]}] V[{box[2]},{box[3]}]: status {pr.status}, min eigenvalue over all Bernstein Gram matrices = {eps.value}  ({time.time()-t0:.0f}s)", flush=True)
