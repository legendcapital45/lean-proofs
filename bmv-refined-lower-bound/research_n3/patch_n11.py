"""Part B for n = 11: re-certify the s-boxes on which the first-order fine7 run gave a weighted row bound >= THR.

The first-order run (partB_n11_fine7.log, per-box results in partB_n11_B1_fine7.json) certified every s-box except
70 boxes of width 1/128 in s in [-6.547, -6.0], where fine7 switches from s-boxes of width 1/512 to 1/128 and the
s-derivative term of the first-order enclosure grows four-fold (bounds up to 1.423). This script recomputes those boxes
(the same s-boxes, endpoints taken from the json) with the second-order box bounds (B1') and their adaptive refinement
(BMV_ORDER=2) and the third boundary series (BMV_SERIES3=1), on the standard u-grid with the same U = 50.

Each s-box bound is an independent rigorous upper bound for sup_{s in box} of the weighted row sum over |u| <= U, so the
merged list (per box the smaller of the two bounds; for the d(w) enclosure used by (B2)/(B3) the larger one) is again a
certificate for (B1) on the same s-boxes. Output:
    partB_n11_patch.json   the recomputed boxes with both bounds
    partB_n11_B1.json      the merged list, read by  BMV_GRID=fine7 BMV_U=50 BMV_SMAX=50 python partB_n.py 11 7 final

usage:  ../.venv/bin/python patch_n11.py [procs] [THR]
"""
import os, sys, json, time

SET = dict(BMV_ORDER="2", BMV_SERIES3="1", BMV_SERIES3_K="80", BMV_GRID="standard", BMV_UF="256", BMV_SF="128",
           BMV_U="50", BMV_SMAX="50", BMV_REFTOL="1e-3", BMV_REFRATIO="1.0", BMV_REFDEPTH="1", BMV_REFU="2", BMV_REFS="4")
os.environ.update(SET)                      # before partB_n / rig read them (also inherited by the pool workers)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import partB_n as PB

N = 11
SRC, PATCH, OUT = "partB_n11_B1_fine7.json", "partB_n11_patch.json", "partB_n11_B1.json"


def one(box):
    t = time.time(); r = PB.sbox(box)
    return r, time.time() - t, PB._G.get("nref")


if __name__ == "__main__":
    t0 = time.time()
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    print("settings: " + " ".join(f"{k}={v}" for k, v in SET.items()), flush=True)
    old = [tuple(r) for r in json.load(open(SRC))["res"]]
    sel = [i for i, r in enumerate(old) if r[2] >= THR]
    assert sel and all(old[i][0] is not None for i in sel)
    rest = max(r[2] for i, r in enumerate(old) if r[2] < THR)
    print(f"{SRC}: {len(old)} s-boxes, max {max(r[2] for r in old):.5f}; {len(sel)} boxes with bound >= {THR} "
          f"(s in [{old[sel[0]][0]}, {old[sel[-1]][1]}]), all other boxes <= {rest:.5f}", flush=True)
    with Pool(procs, initializer=PB._init, initargs=(N,)) as pool:
        out = pool.map(one, [(old[i][0], old[i][1]) for i in sel], chunksize=1)
    merged = list(old); rows = []
    for i, (r, dt, nref) in zip(sel, out):
        assert (r[0], r[1]) == (old[i][0], old[i][1])
        merged[i] = (r[0], r[1], min(old[i][2], r[2]), max(old[i][3], r[3]))
        rows.append(dict(s0=r[0], s1=r[1], first_order=old[i][2], second_order=r[2], seconds=round(dt, 1), refined=nref))
        print(f"  s-box [{r[0]}, {r[1]}]: first-order {old[i][2]:.5f} -> second-order {r[2]:.5f}  ({dt:.0f}s, refined {nref})",
              flush=True)
    newmax = max(x["second_order"] for x in rows)
    json.dump(dict(settings=SET, threshold=THR, boxes=rows), open(PATCH, "w"), indent=1)
    json.dump(dict(res=[(r[0], r[1], r[2], r[3]) for r in merged]), open(OUT, "w"))
    worst = max(merged, key=lambda r: r[2])
    print(f"recomputed {len(rows)} boxes: max second-order bound {newmax:.5f}", flush=True)
    print(f"merged (B1) max weighted row bound over all {len(merged)} s-boxes: {worst[2]:.5f} "
          f"(s-box [{worst[0]},{worst[1]}])   ({time.time() - t0:.0f}s)", flush=True)
