"""Corner chart certificate for E_{5,5} near A = diag(1,0,0) (real B).
x = 1, y = Y^2, z = (1-t) Y^2,  (Y,t) in [0,Y0] x [0,1].  Three-tier basis per block:
  tier 0: W0 (edge squares)       scale 1
  tier 1: W1' (rest of the face)  scale Y^2 t      (= y - z)
  tier 2: W1b (l11-free part)     scale Y^5 t      (= (y - z) y^{3/2})
Polynomial Gram G~(Y,t); PSD via Bernstein coefficient matrices of degree (10,5) on the chart; identity split by
Y^P t^Q groups (each unknown lies in one group) -> exact projection; exact LDL^T."""
import sys, time, numpy as np, cvxpy as cp, scipy.sparse as sp
from fractions import Fraction as Fr
import flint
import strip as ST, sos_cert as SC, boxes, corner_point as CP
DY, DT = 10, 5
SC_EXP = {0: (0, 0), 1: (2, 1), 2: (5, 1)}
def E_coeffs():
    model = CP.model; W = boxes.W_polys(model)
    ctx = flint.fmpq_mpoly_ctx.get(("Y", "t"), "lex"); Y, t = ctx.gens(); one = ctx.from_dict({(0, 0): 1})
    xs = {0: one, 1: Y * Y, 2: (one - t) * Y * Y}; out = {}
    for c in boxes.classes:
        h = [one] + [0 * one] * 5
        for i in c:
            for k in range(1, 6): h[k] = h[k] + xs[i] * h[k - 1]
        p = one
        for i in c: p = p * xs[i]
        D = h[5] * flint.fmpq(1, 126) - p
        wd = {tuple(int(x) for x in kk): Fr(int(flint.fmpq(v).p), int(flint.fmpq(v).q)) for kk, v in W[c].to_dict().items()}
        for (pY, pt), co in D.to_dict().items():
            co = flint.fmpq(co); cf = Fr(int(co.p), int(co.q)); tgt = out.setdefault((int(pY), int(pt)), {})
            for g, wv in wd.items(): tgt[g] = tgt.get(g, 0) + cf * wv
    return {k: {g: v for g, v in d.items() if v != 0} for k, d in out.items()}
LABEL = "real"
def run(Y0, D=10**6, box=None, scs_eps=1e-9, max_iters=60000):
    Ya, Yb, ta, tb = box if box is not None else (Fr(0), Y0, Fr(0), Fr(1))
    t0 = time.time(); T = CP.tiers(); Eco = E_coeffs()
    Bs, tier = {}, {}
    for k, (w0, w1, w1b) in T.items():
        Bs[k] = w0 + w1 + w1b; tier[k] = [0] * len(w0) + [1] * len(w1) + [2] * len(w1b)
    def shift(k, i, j):
        a, b = SC_EXP[tier[k][i]], SC_EXP[tier[k][j]]; return (a[0] + b[0], a[1] + b[1])
    prods = {(k, i, j): ST.poly_mul(Bs[k][i], Bs[k][j]) for k in Bs for i in range(len(Bs[k])) for j in range(i, len(Bs[k]))}
    allowed = lambda k, i, j, p, q: (p + shift(k, i, j)[0] <= DY and q + shift(k, i, j)[1] <= DT and (p + shift(k, i, j)[0]) % 2 == 0)
    gset = set(g for d in Eco.values() for g in d)
    for pr in prods.values(): gset |= set(pr)
    gidx = {g: r for r, g in enumerate(sorted(gset))}; NG = len(gidx)
    scale = float(max(abs(v) for d in Eco.values() for v in d.values()))
    G = {(k, p, q): cp.Variable((len(Bs[k]),) * 2, symmetric=True) for k in Bs for p in range(DY + 1) for q in range(DT + 1)}
    eps = cp.Variable(); cons = [eps <= 1]
    for (k, p, q), Gv in G.items():
        n = len(Bs[k]); mask = np.array([[0.0 if allowed(k, min(i, j), max(i, j), p, q) else 1.0 for j in range(n)] for i in range(n)])
        if mask.any(): cons.append(cp.multiply(mask, Gv) == 0)
    groups = {}
    for (k, i, j), pr in prods.items():
        a, b = shift(k, i, j); n = len(Bs[k])
        for g, v in pr.items(): groups.setdefault((k, a, b), []).append((gidx[g], i * n + j, float(v) * (1 if i == j else 2)))
    mats = {key: sp.csr_matrix(([r[2] for r in rr], ([r[0] for r in rr], [r[1] for r in rr])), shape=(NG, len(Bs[key[0]]) ** 2)) for key, rr in groups.items()}
    for P in range(0, DY + 1, 2):
        for Q in range(DT + 1):
            terms = [(M, G[(k, P - a, Q - b)]) for (k, a, b), M in mats.items() if 0 <= P - a <= DY and 0 <= Q - b <= DT]
            target = np.zeros(NG)
            for g, v in Eco.get((P, Q), {}).items(): target[gidx[g]] = float(v) / scale
            if not terms: assert not np.any(target); continue
            act = sorted(set().union(*[set(M.nonzero()[0]) for M, _ in terms]))
            assert all(target[r] == 0 for r in set(range(NG)) - set(act)), "unreachable target"
            sel = sp.csr_matrix((np.ones(len(act)), (range(len(act)), act)), shape=(len(act), NG))
            cons.append(sum(sel @ (M @ cp.vec(Gv, order="C")) for M, Gv in terms) == target[act])
    TY = np.array(ST.bern_T(DY, Ya, Yb), float); TT = np.array(ST.bern_T(DT, ta, tb), float)
    for k in Bs:
        n = len(Bs[k])
        for a in range(DY + 1):
            for b in range(DT + 1):
                cons.append(sum(TY[a, p] * TT[b, q] * G[(k, p, q)] for p in range(DY + 1) for q in range(DT + 1)) - eps * np.eye(n) >> 0)
    pr = cp.Problem(cp.Maximize(eps), cons); pr.solve(solver=cp.SCS, max_iters=max_iters, eps_abs=scs_eps, eps_rel=scs_eps)
    print(f"corner chart box Y in [{Ya},{Yb}] (y in [{float(Ya)**2:.4f},{float(Yb)**2:.4f}]), t in [{ta},{tb}]: SCS {pr.status}, margin {float(eps.value):.4e}  ({time.time()-t0:.0f}s)", flush=True)
    if eps.value is None or eps.value < 1e-6: return False
    x = {}
    for (k, p, q), Gv in G.items():
        M = Gv.value * scale; n = M.shape[0]
        for i in range(n):
            for j in range(i, n):
                if allowed(k, i, j, p, q): x[(k, p, q, i, j)] = Fr(round(M[i, j] * D), D)
    grp = {}
    for key in x:
        k, p, q, i, j = key; a, b = shift(k, i, j); grp.setdefault((p + a, q + b), []).append(key)
    for (P, Q), keys in grp.items():
        target = Eco.get((P, Q), {}); cur = {}
        for key in keys:
            k, p, q, i, j = key; m_ = 1 if i == j else 2
            for g, v in prods[(k, i, j)].items(): cur[g] = cur.get(g, 0) + m_ * v * x[key]
        res = {g: target.get(g, 0) - cur.get(g, 0) for g in set(target) | set(cur)}
        if all(v == 0 for v in res.values()): continue
        rows = sorted(res); ridx = {g: r for r, g in enumerate(rows)}
        cols = {key: {ridx[g]: (1 if key[3] == key[4] else 2) * v for g, v in prods[(key[0], key[3], key[4])].items() if g in ridx} for key in keys}
        nr = len(rows); Mm = flint.fmpq_mat(nr, nr); acc = {}
        for col in cols.values():
            it_ = list(col.items())
            for a_, va in it_:
                for b_, vb in it_: acc[(a_, b_)] = acc.get((a_, b_), 0) + va * vb
        for (a_, b_), v in acc.items(): Mm[a_, b_] = flint.fmpq(v.numerator, v.denominator)
        R, rank = Mm.rref(); piv = []; rr = 0
        for c_ in range(nr):
            if rr < rank and R[rr, c_] != 0: piv.append(c_); rr += 1
        MS = flint.fmpq_mat(rank, rank); rS = flint.fmpq_mat(rank, 1)
        for u_, pu in enumerate(piv):
            rv = res[rows[pu]]; rS[u_, 0] = flint.fmpq(rv.numerator, rv.denominator)
            for w_, pw in enumerate(piv): MS[u_, w_] = Mm[pu, pw]
        yv = MS.solve(rS); y = {piv[u_]: Fr(int(flint.fmpq(yv[u_, 0]).p), int(flint.fmpq(yv[u_, 0]).q)) for u_ in range(rank)}
        for key, col in cols.items(): x[key] += sum(v * y.get(r, 0) for r, v in col.items())
    tot = {}
    for (k, p, q, i, j), val in x.items():
        m_ = 1 if i == j else 2; a, b = shift(k, i, j)
        for g, v in prods[(k, i, j)].items():
            kk = (p + a, q + b); tot.setdefault(kk, {}); tot[kk][g] = tot[kk].get(g, 0) + m_ * v * val
    ok_id = all(tot.get(pq, {}).get(g, 0) == Eco.get(pq, {}).get(g, 0) for pq in set(tot) | set(Eco) for g in set(tot.get(pq, {})) | set(Eco.get(pq, {})))
    print(f"  exact identity: {ok_id}  ({time.time()-t0:.0f}s)", flush=True)
    TYx = ST.bern_T(DY, Ya, Yb); TTx = ST.bern_T(DT, ta, tb); ok_psd = True
    for k in Bs:
        n = len(Bs[k])
        for a in range(DY + 1):
            for b in range(DT + 1):
                Mab = [[Fr(0)] * n for _ in range(n)]
                for (kk, p, q, i, j), val in x.items():
                    if kk == k:
                        f = TYx[a][p] * TTx[b][q]
                        if f: Mab[i][j] += f * val
                for i in range(n):
                    for j in range(i): Mab[i][j] = Mab[j][i]
                if not SC.ldl_psd(Mab): ok_psd = False
    ok = ok_id and ok_psd
    print(f"corner chart box Y in [{Ya},{Yb}], t in [{ta},{tb}] (y = Y^2, z = (1-t)Y^2): identity {ok_id}, Bernstein Gram PSD {ok_psd} -> "
          + (f"CERTIFIED for all {LABEL} PSD B" if ok else "NOT certified") + f"  ({time.time()-t0:.0f}s)", flush=True)
    return ok
if __name__ == "__main__":
    # usage: corner.py Ya Yb ta tb [scs_eps]
    Ya, Yb, ta, tb = (Fr(x) for x in sys.argv[1:5]); e = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-7
    Dr = int(float(sys.argv[6])) if len(sys.argv) > 6 else 10**6          # rounding denominator for the Gram entries
    run(Yb, D=Dr, box=(Ya, Yb, ta, tb), scs_eps=e)
