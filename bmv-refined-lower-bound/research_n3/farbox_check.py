"""Part B, the box w' < e^SMIN (first-order enclosures, sbox with s0 = None), for n >= 12 with U = SMAX = 60.

1. With SMIN = -60 this box covers v = w' e^{-u} in [0, e^{SMIN+U}] = [0, 1], so alpha_v = (v/(v+1))^{1/3} ranges over
   [0, 0.79]; the interval enclosure of d(v)^2 then contains negative numbers and its square root fails.  The first n = 12
   run (partB_n12_smin60.log) stopped there.  With SMIN = -80 (BMV_SMIN), v <= e^{-20}.
2. With the standard u-boxes (1/256 on |u| <= 8) its row bound is 0.60, 1.75, 3.92 for n = 12, 13, 14, although R is
   tiny there (R -> -ETA e^{-LAM|u|}/c_n as w' -> 0): the u-derivative enclosure over a box of the clean forms (used for
   beta > 1/2, i.e. u < 3 ln 2) is loose, and the first-order term du/2 sup|R_u| sums to O(1).  Splitting the u-boxes
   F-fold (BMV_FARF = F in partB_n.py) brings it down roughly like 1/F^2.
usage:  ../.venv/bin/python farbox_check.py n [F ...]          (output: farbox_check.log)
"""
import os, sys, time, numpy as np
os.environ.update(BMV_ORDER="2", BMV_SERIES3="1", BMV_SERIES3_K="80", BMV_GRID="standard", BMV_UF="256", BMV_SF="128",
                  BMV_U="60", BMV_SMAX="60", BMV_SMIN="-80", BMV_REFTOL="1e-3", BMV_REFRATIO="1.0", BMV_REFDEPTH="1",
                  BMV_REFU="2", BMV_REFS="4")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partB_n as PB


def far(F):
    """the standard u-boxes split F-fold (as far_sides() in partB_n.py with BMV_FARF = F)"""
    base = PB.u_nodes()
    if F == 1:
        return PB._G["sides"], 2 * (len(base) - 1)
    t = np.arange(F) / F
    fine = np.concatenate([(base[:-1, None] + (base[1:] - base[:-1])[:, None] * t[None, :]).ravel(), base[-1:]])
    cfg = PB._G["cfg"]
    return [PB.Side(PB._G["n"], sg, cfg["ETA"], cfg["LAM"], PB._G["M"], nodes=fine, second=False) for sg in (+1, -1)], \
        2 * (len(fine) - 1)


if __name__ == "__main__":
    n = int(sys.argv[1]); Fs = [int(f) for f in sys.argv[2:]] or [1, 8, 16, 32]
    PB._init(n)
    PB.SMIN = -60                                    # the setting of the first n = 12 run
    PB._G["far"] = PB._G["sides"]
    try:
        r = PB.sbox((None, None)); print(f"n={n}, SMIN=-60, U=60: row bound {r[2]:.5f}", flush=True)
    except ValueError as e:
        print(f"n={n}, SMIN=-60, U=60: ValueError: {e}", flush=True)
    PB.SMIN = -80
    for F in Fs:
        t = time.time(); PB._G["far"], K = far(F)
        r = PB.sbox((None, None))
        print(f"n={n}, SMIN=-80, U=60, u-boxes split {F}-fold ({K} u-boxes): row bound {r[2]:.5f}, d <= {r[3]:.6f}"
              f"  ({time.time() - t:.0f}s)", flush=True)
