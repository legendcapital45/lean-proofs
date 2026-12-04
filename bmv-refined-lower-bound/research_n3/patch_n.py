"""Part B, second pass: re-certify the s-boxes of a finished (B1) run whose weighted row bound is >= THR, with the box
settings of the environment (typically stronger adaptive refinement: BMV_REFTOL, BMV_REFRATIO, BMV_REFDEPTH, ...).

This generalises patch_n11.py. Every s-box bound is an independent rigorous upper bound for sup_{s in box} of the
weighted row sum over |u| <= U, whatever the u-partition and refinement used for it, so the merged list (per s-box the
smaller of the row bounds, and the larger of the two d(w) enclosures, which (B2)/(B3) use) is again a certificate for
(B1) on the same s-boxes. The s-boxes are taken from the run's json and checked against the current grid; U, SMAX and
SMIN must be those of the run (the tails (B2), (B3) are computed for them), so the same BMV_U, BMV_SMAX, BMV_SMIN,
BMV_GRID, BMV_UF, BMV_SF, BMV_FARF and BMV_RESCALE must be set.

usage:  env <run settings> <refinement settings> ../.venv/bin/python patch_n.py n THR procs [label]
  reads and rewrites partB_n{n}{TAG}_B1.json (the first call keeps the run's original as partB_n{n}{TAG}_B1_pass1.json)
  and appends the recomputed boxes to partB_n{n}{TAG}_patch.json. Afterwards
      env <run settings> ../.venv/bin/python partB_n.py n procs final
  reads the merged list and evaluates (B2), (B3) and the result.
"""
import os, sys, json, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import partB_n as PB

KEYS = ("BMV_ORDER BMV_SERIES3 BMV_SERIES3_K BMV_GRID BMV_UF BMV_SF BMV_U BMV_SMAX BMV_SMIN BMV_FARF BMV_RESCALE "
        "BMV_REFTOL BMV_REFRATIO BMV_REFDEPTH BMV_REFU BMV_REFS").split()


def one(box):
    t = time.time(); r = PB.sbox_safe(box)
    return r, time.time() - t, PB._G.get("nref")


if __name__ == "__main__":
    t0 = time.time()
    n, THR, procs = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    label = sys.argv[4] if len(sys.argv) > 4 else ""
    F, F1, FP = (f"partB_n{n}{PB.TAG}_B1.json", f"partB_n{n}{PB.TAG}_B1_pass1.json", f"partB_n{n}{PB.TAG}_patch.json")
    settings = {k: os.environ.get(k) for k in KEYS if os.environ.get(k) is not None}
    print(f"patch {label}: settings " + " ".join(f"{k}={v}" for k, v in settings.items()), flush=True)
    if not os.path.exists(F1):
        shutil.copyfile(F, F1)
    old = [tuple(r) for r in json.load(open(F))["res"]]
    sn = PB.s_nodes(); boxes = [(None, None)] + list(zip(sn[:-1], sn[1:]))
    assert len(old) == len(boxes) and all((r[0], r[1]) == tuple(b) for r, b in zip(old, boxes)), "s-grid differs from the run"
    sel = [i for i, r in enumerate(old) if r[2] >= THR]
    print(f"{F}: {len(old)} s-boxes, max {max(r[2] for r in old):.5f}; {len(sel)} boxes with bound >= {THR}", flush=True)
    if not sel:
        sys.exit(0)
    with Pool(procs, initializer=PB._init, initargs=(n,)) as pool:
        out = pool.map(one, [boxes[i] for i in sel], chunksize=1)
    merged = list(old); rows = []
    for i, (r, dt, nref) in zip(sel, out):
        assert (r[0], r[1]) == (old[i][0], old[i][1])
        # a box that could not be evaluated again (sbox_safe: bound inf) keeps its first-pass bounds
        dnew = old[i][3] if r[3] == float("inf") else max(old[i][3], r[3])
        merged[i] = (old[i][0], old[i][1], min(old[i][2], r[2]), dnew)
        rows.append(dict(s0=old[i][0], s1=old[i][1], before=old[i][2], after=r[2], seconds=round(dt, 1), refined=nref))
    prev = json.load(open(FP)) if os.path.exists(FP) else dict(passes=[])
    prev["passes"].append(dict(label=label, threshold=THR, settings=settings, boxes=rows))
    json.dump(prev, open(FP, "w"), indent=1)
    json.dump(dict(res=[(r[0], r[1], r[2], r[3]) for r in merged]), open(F, "w"))
    worst = max(merged, key=lambda r: r[2]); still = sum(1 for x in rows if x["after"] >= THR)
    print(f"recomputed {len(rows)} boxes: max new bound {max(x['after'] for x in rows):.5f}; {still} still >= {THR}", flush=True)
    for x in sorted(rows, key=lambda x: -x["after"])[:5]:
        print(f"  s-box [{x['s0']}, {x['s1']}]: {x['before']:.5f} -> {x['after']:.5f}  ({x['seconds']:.0f}s, refined {x['refined']})",
              flush=True)
    print(f"merged (B1) max weighted row bound over all {len(merged)} s-boxes: {worst[2]:.5f} "
          f"(s-box [{worst[0]},{worst[1]}])   ({time.time() - t0:.0f}s)", flush=True)
