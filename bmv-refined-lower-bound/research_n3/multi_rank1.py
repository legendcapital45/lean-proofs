"""Float experiment: Perron value of |R'| when the comparison operator gets k rank-one PSD terms
(the top-k positive eigencomponents of R). Uses the n's stored multiplier m (weight_n{n}.json) if present."""
import os, sys, json, numpy as np
sys.path.insert(0, os.getcwd())
from scipy.sparse.linalg import eigsh
import weight_design as WD
n = int(sys.argv[1]); h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.04
cfg = json.load(open(f"weight_n{n}.json")) if os.path.exists(f"weight_n{n}.json") else {}
mfun = None
if "m" in cfg:
    m = cfg["m"]; xn = m["x0"] + m["dx"] * np.arange(len(m["ys"])); ym = np.array(m["ys"])
    mfun = lambda x: 1.0 + np.interp(x, xn, ym, left=0.0, right=0.0)
s, R = WD.residual_matrix(n, 0.5, 30.0, h=h, mfun=mfun)
Rh = R * h
ev, V = np.linalg.eigh((Rh + Rh.T) / 2)
pos = ev[::-1][:6]
print(f"n={n} (h={h}, N={len(s)}, multiplier={'yes' if mfun else 'no'}): top eigenvalues of R: {np.round(pos, 4)}; lambda_min {ev[0]:.4f}")
for k in range(0, 6):
    Rk = Rh.copy()
    for i in range(1, k + 1):
        if ev[-i] <= 0: break
        Rk -= ev[-i] * np.outer(V[:, -i], V[:, -i])
    A = np.abs(Rk)
    p = eigsh((A + A.T) / 2, k=1, which="LA")[0][0]
    print(f"  {k} rank-one terms: Perron of |R'| = {p:.4f}", flush=True)
