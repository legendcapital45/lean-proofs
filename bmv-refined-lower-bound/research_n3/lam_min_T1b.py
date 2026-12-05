"""Float experiment (NOT rigorous), sharper version of lam_min_T1.py: the three smallest eigenvalues of T_1 in
scientific notation, for each n, on two grids (step h) and two right ends of the s-range (smax), to separate the
true bottom of the spectrum from discretisation and truncation effects.

usage:  VECLIB_MAXIMUM_THREADS=1 ../.venv/bin/python lam_min_T1b.py n1,n2,...
"""
import sys, numpy as np
from scipy.linalg import eigh
import weight_design as WD

ns = [int(x) for x in sys.argv[1].split(",")]
for n in ns:
    for h, smax in ((0.04, 25.0), (0.02, 25.0), (0.04, 35.0)):
        s, PHI, KV, d0 = WD.matrices(n, 0.5, 30.0, h=h, smin=-45.0, smax=smax)
        ev, V = eigh(PHI * h, subset_by_index=[0, 2])
        loc = s[np.argmax(np.abs(V[:, 0]))]
        print(f"n={n:>2} h={h} s in [-45,{smax:.0f}]: smallest eigenvalues {ev[0]:+.3e} {ev[1]:+.3e} {ev[2]:+.3e}"
              f"  (eigenvector peak at s = {loc:.2f})", flush=True)
