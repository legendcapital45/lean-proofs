"""Adaptive exact box certification of E_{5,5} >= 0 over a region of eigenvalue space (S,V).
For each box: the 24 tensor-Bernstein vectors d_k of Dh = Delta/V^2 (degree (5,3)) each get an EXACT SOS
certificate for E_{d_k} = sum_c (d_k)_c W_c (facial reduction: zero set {B diagonal} + Newton polytope;
SDP; rational rounding; exact projection; exact LDL^T).  Since Dh(S,V) = sum_k beta_k(S,V) d_k with
beta_k >= 0, E(a, .) = V^2 sum_k beta_k E_{d_k} is then SOS for every a in the box.
Failing boxes are split (up to a minimum width).  Results are appended to boxcert_<kind>.jsonl."""
import sys, json, time, itertools as it
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog
import boxes, sos_cert as SC
def facial(model, coef, cache):
    sig = tuple(sorted(coef))
    if sig in cache: return cache[sig]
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
    cache[sig] = red; return red
def certify_box(model, W, Dh, box, cache, min_margin=1e-7):
    vecs = boxes.bern_vectors(Dh, box); worst = 1.0
    for k, d in sorted(vecs.items()):
        if any(v < 0 for v in d.values()): return False, f"negative Bernstein coefficient at {k}", -1
        coef = boxes.E_of(d, W); red = facial(model, coef, cache)
        eps, G = SC.solve_sdp(coef, red); worst = min(worst, eps)
        if eps < min_margin: return False, f"vector {k} margin {eps:.2e}", worst
        ok, info = SC.certify(coef, red, G)
        if not ok: return False, f"vector {k}: exact check failed ({info})", worst
    return True, "all 24 Bernstein vectors certified exactly", worst
def run(kind, region, min_width=Fr(1, 64), min_margin=1e-7):
    model = SC.Model(kind); W = boxes.W_polys(model); Dh = boxes.Dhat_polys(); cache = {}
    queue = [region]; done = []; failed = []; t0 = time.time(); log = open(f"boxcert_{kind}.jsonl", "a")
    while queue:
        box = queue.pop(0); tb = time.time()
        ok, why, worst = certify_box(model, W, Dh, box, cache, min_margin)
        rec = {"kind": kind, "box": [str(x) for x in box], "certified": ok, "detail": why, "worst_margin": worst, "seconds": round(time.time() - tb, 1)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(("OK  " if ok else "SPLIT ") + f"S[{box[0]},{box[1]}] V[{box[2]},{box[3]}]  {why}  ({rec['seconds']}s, total {time.time()-t0:.0f}s)", flush=True)
        if ok: done.append(box); continue
        s0, s1, v0, v1 = box
        if s1 - s0 <= min_width and v1 - v0 <= min_width: failed.append(box); continue
        if s1 - s0 >= v1 - v0: sm = (s0 + s1) / 2; queue += [(s0, sm, v0, v1), (sm, s1, v0, v1)]
        else: vm = (v0 + v1) / 2; queue += [(s0, s1, v0, vm), (s0, s1, vm, v1)]
    area = sum((b[1] - b[0]) * (b[3] - b[2]) for b in done)
    print(f"[{kind}] region S[{region[0]},{region[1]}] V[{region[2]},{region[3]}]: certified {len(done)} boxes "
          f"(area {float(area):.4f}), uncertified {len(failed)} minimal boxes; {time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__":
    kind = sys.argv[1]; region = tuple(Fr(x) for x in sys.argv[2:6])
    run(kind, region, min_margin=float(sys.argv[6]) if len(sys.argv) > 6 else 1e-7)
