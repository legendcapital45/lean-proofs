"""Box strategy for E_{5,5} over ALL eigenvalues.
E(a,B) = sum_c Delta_c(a) W_c(B) over the 18 walk classes c (vertex multisets of size 5 using >= 2 vertices).
With x=1, y=1-V+VS, z=1-V, each Dh_c = Delta_c / V^2 is a polynomial in (S,V).  On a box, the tensor Bernstein
expansion gives Dh(S,V) = sum_k beta_k(S,V) d_k with beta_k >= 0, sum beta_k = 1.  Hence if every
E_{d_k} := sum_c (d_k)_c W_c is SOS (on PSD B), then E(a,.) is SOS for every a in the box (E is linear in d).
This script tests the SDP margin of each Bernstein vector on a given box (numerical)."""
import itertools, sys, time
from fractions import Fraction as Fr
from math import comb
import numpy as np, flint
import sos_cert as SC
classes = sorted(set(tuple(sorted(w)) for w in itertools.product(range(3), repeat=5)))
classes = [c for c in classes if len(set(c)) >= 2]                       # 18 classes
def W_polys(model):
    B = model.B(); one = model.ctx.from_dict({(0,) * model.nv: 1}); W = {c: 0 * one for c in classes}
    for w in itertools.product(range(3), repeat=5):
        c = tuple(sorted(w))
        if c not in W: continue
        re, im = one, 0 * one
        for t in range(5):
            br, bi = B[w[t]][w[(t + 1) % 5]]; re, im = re * br - im * bi, re * bi + im * br
        W[c] = W[c] + re
    return W
def Dhat_polys():
    ctx = flint.fmpq_mpoly_ctx.get(("S", "V"), "lex"); S, V = ctx.gens(); one = ctx.from_dict({(0, 0): 1})
    xs = {0: one, 1: one - V + V * S, 2: one - V}
    out = {}
    for c in classes:
        h = [one] + [0 * one] * 5
        for i in c:
            for k in range(1, 6): h[k] = h[k] + xs[i] * h[k - 1]
        p = one
        for i in c: p = p * xs[i]
        D = h[5] * flint.fmpq(1, 126) - p
        q = D / (V * V); assert q * V * V == D
        out[c] = q
    return out
def bern_vectors(Dh, box, dS=5, dV=3):
    """tensor Bernstein coefficients of each Dh_c on box=(s0,s1,v0,v1) -> list of vectors (dict c -> Fraction)"""
    s0, s1, v0, v1 = [Fr(x) for x in box]; vecs = {}
    for c, p in Dh.items():
        g = [[Fr(0)] * (dV + 1) for _ in range(dS + 1)]
        for (i, j), co in p.to_dict().items():
            q = flint.fmpq(co); g[int(i)][int(j)] = Fr(int(q.p), int(q.q))
        # affine change S = s0 + (s1-s0) s, V = v0 + (v1-v0) v, then power -> Bernstein in each variable
        def shift(a, t0, hh):
            b = list(a); m = len(b) - 1
            for kk in range(m):
                for i in range(m - 1, kk - 1, -1): b[i] += t0 * b[i + 1]
            return [b[i] * hh ** i for i in range(m + 1)]
        def tob(a):
            m = len(a) - 1; return [sum(Fr(comb(kk, i), comb(m, i)) * a[i] for i in range(kk + 1)) for kk in range(m + 1)]
        cols = [tob(shift([g[i][j] for i in range(dS + 1)], s0, s1 - s0)) for j in range(dV + 1)]
        rows = [tob(shift([cols[j][i] for j in range(dV + 1)], v0, v1 - v0)) for i in range(dS + 1)]
        for i in range(dS + 1):
            for j in range(dV + 1): vecs.setdefault((i, j), {})[c] = rows[i][j]
    return vecs
def E_of(d, W):
    tot = None
    for c, w in W.items():
        if d[c] == 0: continue
        term = w * flint.fmpq(d[c].numerator, d[c].denominator)
        tot = term if tot is None else tot + term
    return {tuple(int(x) for x in k): Fr(int(flint.fmpq(v).p), int(flint.fmpq(v).q)) for k, v in tot.to_dict().items()}
def margin_of(coef, model):
    """facial reduction (zero set + Newton) and SDP margin for a coefficient dict"""
    import itertools as it
    from scipy.optimize import linprog
    mons = sorted(e for e in it.product(range(6), repeat=model.nv) if sum(e) == 5)
    P = np.array([list(e) for e in coef], float); A_eq = np.vstack([P.T, np.ones(len(P))])
    keep = [m for m in mons if linprog(np.zeros(len(P)), A_eq=A_eq, b_eq=np.concatenate([2 * np.array(m, float), [1.0]]),
                                        bounds=(0, None), method="highs").status == 0]
    cls = lambda e: tuple(sum(e[v] for v in grp) % 2 for grp in model.groups)
    blocks = {}
    for e in keep: blocks.setdefault(cls(e), []).append(e)
    pts = model.zero_points(60); red = {}
    for key, blk in blocks.items():
        basis = SC.nullspace_exact([[SC.mono_val(e, p) for e in blk] for p in pts])
        if basis: red[key] = (blk, basis)
    eps, G = SC.solve_sdp(coef, red)
    return eps, red, G
if __name__ == "__main__":
    kind = sys.argv[1]; box = [Fr(x) for x in sys.argv[2:6]]
    model = SC.Model(kind); W = W_polys(model); Dh = Dhat_polys()
    vecs = bern_vectors(Dh, box)
    t0 = time.time(); worst = (9, None)
    for k, d in sorted(vecs.items()):
        eps, _, _ = margin_of(E_of(d, W), model)
        worst = min(worst, (eps, k))
        print(f"  Bernstein vector {k}: SDP margin {eps:+.3e}", flush=True)
    print(f"[{kind}] box S in [{box[0]},{box[1]}], V in [{box[2]},{box[3]}]: worst margin {worst[0]:+.3e} at {worst[1]}  ({time.time()-t0:.0f}s)")
