"""Where does a second-order row bound come from?  Per u-range: weighted sums (/hmin) of the main part du*C, the
unrefined bound min(B1, B2), the final contribution after adaptive refinement, and the count of refined boxes."""
import os, sys, time, numpy as np
sys.path.insert(0, os.getcwd())
os.environ["BMV_ORDER"] = "2"
import partB_n as PB
n = int(sys.argv[1]); s0 = float(sys.argv[2]); ds = float(sys.argv[3])
PB._init(n); PB._G["diag"] = True
t = time.time(); r = PB.sbox2((s0, s0 + ds)); W = PB._G["W"]
hmin = W.ext(np.array([s0]), np.array([s0 + ds]), np.minimum)[0]
print(f"n={n} s-box [{s0}, {s0+ds}]: row {r[2]:.4f}  ({time.time()-t:.1f}s, refined boxes {PB._G['nref']})")
edges = [0, 1, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30, 100]
for d in PB._G["diag_out"]:
    um, du = d["um"], d["du"]
    hmax = W.ext(s0 - (um + du / 2), s0 + ds - (um - du / 2), np.maximum) / hmin
    base = np.minimum(d["B1"], d["B2"]) * hmax; main = d["main"] * hmax; fin = d["contrib"]
    print(f" side {d['sign']:+d}: main {main.sum():.4f}, unrefined {base.sum():.4f}, final {fin.sum():.4f}")
    au = np.abs(um); refined = np.zeros(len(um), bool); refined[d["sel"]] = True
    for a, b in zip(edges[:-1], edges[1:]):
        m = (au >= a) & (au < b)
        if not m.any() or base[m].sum() < 1e-3: continue
        print(f"   |u| in [{a},{b}): main {main[m].sum():.4f}  unrefined {base[m].sum():.4f}  final {fin[m].sum():.4f}  refined {refined[m].sum()}/{m.sum()}")
