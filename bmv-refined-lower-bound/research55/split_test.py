"""Edge strategy test.  Two-vertex walk classes give manifestly SOS polynomials (products of beta_i, |b_ij|^2,
which are sums of squares in L), with Delta_c >= 0.  Near the edge y = z (S = 0) put E_23 aside and certify
E - E_23 on the face of B21 = B31 = 0 (where it vanishes for EVERY a); near y = x (S = 1) put E_12 aside
and use the face B31 = B32 = 0.  Prints SDP margins."""
import sys, random
from fractions import Fraction as Fr
import boxes, sos_cert as SC
def face_points(model, face, N=60, seed=1):
    rnd = random.Random(seed); R = lambda: Fr(rnd.randint(-40, 40), rnd.randint(1, 9)); pts = []
    cx = model.kind == "complex"
    def P(l11, l21, l22, l31, l32, l33):          # l31 may be a pair (u, v) in the complex model
        if cx: return (l11, l21, l22, l31[0], l31[1], l32, l33)
        return (l11, l21, l22, l31[0], l32, l33)
    for _ in range(N):
        if face == "edge0":    # row1 orthogonal to rows 2 and 3
            pts.append(P(0, R(), R(), (R(), R() if cx else 0), R(), R()))
            pts.append(P(R(), 0, R(), (0, 0), R(), R()))
        elif face == "edge1":  # row3 orthogonal to rows 1 and 2
            pts.append(P(R(), R(), R(), (0, 0), 0, R()))
            pts.append(P(R(), R(), 0, (0, 0), R(), R()))
            l21, l22, u = R(), R(), R()
            while l22 == 0: l22 = R()
            pts.append(P(0, l21, l22, (u, 0), -u * l21 / l22, R()))
            pts.append(P(0, 0, R(), (R(), R() if cx else 0), 0, R()))
    return pts
def margin(model, coef, face):
    import itertools as it, numpy as np
    from scipy.optimize import linprog
    mons = sorted(e for e in it.product(range(6), repeat=model.nv) if sum(e) == 5)
    P = np.array([list(e) for e in coef], float); A_eq = np.vstack([P.T, np.ones(len(P))])
    keep = [m for m in mons if linprog(np.zeros(len(P)), A_eq=A_eq, b_eq=np.concatenate([2 * np.array(m, float), [1.0]]),
                                        bounds=(0, None), method="highs").status == 0]
    cls = lambda e: tuple(sum(e[v] for v in grp) % 2 for grp in model.groups)
    blocks = {}
    for e in keep: blocks.setdefault(cls(e), []).append(e)
    pts = face_points(model, face) if face != "full" else model.zero_points(60); red = {}
    for key, blk in blocks.items():
        basis = SC.nullspace_exact([[SC.mono_val(e, p) for e in blk] for p in pts])
        if basis: red[key] = (blk, basis)
    eps, G = SC.solve_sdp(coef, red)
    return eps, sum(len(b[1]) for b in red.values())
def delta_vec(y, z):
    a = {0: Fr(1), 1: Fr(y), 2: Fr(z)}; return {c: SC.Dex([a[i] for i in c]) for c in boxes.classes}
if __name__ == "__main__":
    kind = sys.argv[1]; model = SC.Model(kind); W = boxes.W_polys(model)
    tests = [("edge0", "drop23", "1/2", "1/2"), ("edge0", "drop23", "0", "0"), ("edge0", "drop23", "453/5000", "181/2000"),
             ("edge0", "drop23", "27/10000", "1/2000"), ("edge0", "drop23", "1/2", "99/200"), ("edge0", "drop23", "1/2", "1/4"),
             ("edge1", "drop12", "1", "1/2"), ("edge1", "drop12", "99/100", "1/2"), ("edge1", "drop12", "1", "0")]
    for face, drop, y, z in tests:
        d = delta_vec(y, z)
        for c in boxes.classes:
            if (drop == "drop23" and 0 not in c) or (drop == "drop12" and 2 not in c): d[c] = Fr(0)
        eps, dim = margin(model, boxes.E_of(d, W), face)
        print(f"[{kind}] (y,z)=({y},{z})  certify E - E_{drop[-2:]} on face {face} ({dim} squares): SDP margin {eps:+.3e}", flush=True)
