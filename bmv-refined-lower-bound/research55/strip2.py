"""Edge-strip certificate near y = z, well-conditioned version.
S = h*s, s in [0,1].  Basis z~ = (W0, s*W1h) with W1h = h*W1.  Gram G~(s,V) = sum_{p<=5,q<=3} s^p V^q G_{p,q}
(per parity block).  Identity E(hs,V,L)/V^2 == sum_b z~^T G~_b z~ (only nonzero rows), PSD on [0,1]x[v0,v1]
via Bernstein coefficient matrices >= eps I."""
import sys, time, numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
import strip as ST, sos_cert as SC
PS, QV = ST.PS, ST.QV
def build(bases, Eco, h, v0, v1):
    TS = np.array(ST.bern_T(PS, Fr(0), Fr(1)), float); TV = np.array(ST.bern_T(QV, v0, v1), float)
    prods = {}; gset = set()
    for k, (w0, w1) in bases.items():
        B = w0 + [{e: c * h for e, c in p.items()} for p in w1]; n0 = len(w0)
        for i in range(len(B)):
            for j in range(i, len(B)):
                s = (1 if i < n0 else 0) + (1 if j < n0 else 0); pr = ST.poly_mul(B[i], B[j])
                prods[(k, i, j)] = (2 - s, pr); gset |= set(pr)
    Ech = {}
    for (p, q), d in Eco.items():
        f = h ** p
        Ech[(p, q)] = {g: v * f for g, v in d.items()}; gset |= set(d)
    gidx = {g: r for r, g in enumerate(sorted(gset))}; NG = len(gidx)
    scale = float(max(abs(v) for d in Ech.values() for v in d.values()))
    G = {(k, p, q): cp.Variable((len(bases[k][0]) + len(bases[k][1]),) * 2, symmetric=True) for k in bases for p in range(PS + 1) for q in range(QV + 1)}
    eps = cp.Variable(); cons = [eps <= 1]
    blockrows = {}
    for k, (w0, w1) in bases.items():
        n = len(w0) + len(w1); rows = {0: [], 1: [], 2: []}
        for (kk, i, j), (shift, pr) in prods.items():
            if kk == k:
                for g, v in pr.items(): rows[shift].append((gidx[g], i * n + j, float(v) * (1 if i == j else 2)))
        blockrows[k] = (n, {sh: sp.csr_matrix((list(zip(*r))[2], (list(zip(*r))[0], list(zip(*r))[1])), shape=(NG, n * n)) if r else None for sh, r in rows.items()})
    neq = 0
    for P in range(PS + 3):
        for Q in range(QV + 1):
            terms = []
            for k, (n, mats) in blockrows.items():
                for sh in (0, 1, 2):
                    p = P - sh
                    if 0 <= p <= PS and mats[sh] is not None: terms.append((mats[sh], G[(k, p, Q)]))
            target = np.zeros(NG)
            for g, v in Ech.get((P, Q), {}).items(): target[gidx[g]] = float(v) / scale
            if not terms:
                assert not np.any(target), "unreachable"; continue
            active = set()
            for M, _ in terms: active |= set(M.nonzero()[0])
            assert all(target[r] == 0 for r in range(NG) if r not in active), "target outside reachable rows"
            act = sorted(active); sel = sp.csr_matrix((np.ones(len(act)), (range(len(act)), act)), shape=(len(act), NG))
            cons.append(sum(sel @ (M @ cp.vec(Gv, order="C")) for M, Gv in terms) == target[act]); neq += len(act)
    for k, (w0, w1) in bases.items():
        n = len(w0) + len(w1)
        for a in range(PS + 1):
            for b in range(QV + 1):
                cons.append(sum(TS[a, p] * TV[b, q] * G[(k, p, q)] for p in range(PS + 1) for q in range(QV + 1)) - eps * np.eye(n) >> 0)
    return cp.Problem(cp.Maximize(eps), cons), G, eps, scale, neq
if __name__ == "__main__":
    h, v0, v1 = Fr(sys.argv[1]), Fr(sys.argv[2]), Fr(sys.argv[3])
    t0 = time.time(); model = SC.Model("real"); bases, Eco = ST.setup(model)
    pr, G, eps, scale, neq = build(bases, Eco, h, v0, v1)
    print(f"strip S in [0,{h}], V in [{v0},{v1}]: {neq} identity equations; solving ({time.time()-t0:.0f}s)", flush=True)
    try:
        pr.solve(solver=cp.CLARABEL); print(f"  CLARABEL: {pr.status}, margin {eps.value}  ({time.time()-t0:.0f}s)", flush=True)
    except Exception as ex:
        print("  CLARABEL failed:", str(ex)[:120], flush=True)
        pr.solve(solver=cp.SCS, max_iters=20000, eps_abs=1e-7, eps_rel=1e-7)
        print(f"  SCS: {pr.status}, margin {eps.value}  ({time.time()-t0:.0f}s)", flush=True)
