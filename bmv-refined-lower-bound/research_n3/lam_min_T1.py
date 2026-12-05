"""Float experiment (NOT rigorous): the smallest eigenvalue of the operator T_1 for a range of n.

T_1 is the integral operator with kernel PHI(s, s') on L^2 in s = log w' (Nystrom discretisation of
weight_design.matrices on [-45, 25] with step h). The certificate of Theorem 17 needs I + T_1 > 0, and proves it
through T_1 = P + R with P >= 0 and ||R|| < 1. So 1 + lambda_min(T_1) is the true margin of the kernel inequality for
this n, while 1 - ||R|| is the part of it that the per-n certificate uses.

usage:  VECLIB_MAXIMUM_THREADS=1 ../.venv/bin/python lam_min_T1.py n1,n2,...
"""
import sys, numpy as np
from scipy.linalg import eigh
import weight_design as WD

ns = [int(x) for x in sys.argv[1].split(",")]
print(f"{'n':>3} {'h':>5} {'lambda_min(T1)':>15} {'2nd':>9} {'lambda_max(T1)':>15} {'argmax|v|':>10} {'max|PHI|':>10}", flush=True)
for n in ns:
    for h in (0.04, 0.02):
        s, PHI, KV, d0 = WD.matrices(n, 0.5, 30.0, h=h)
        T = PHI * h
        ev, V = eigh(T, subset_by_index=[0, 1])
        top = eigh(T, eigvals_only=True, subset_by_index=[len(s) - 1, len(s) - 1])[0]
        print(f"{n:>3} {h:>5} {ev[0]:>15.5f} {ev[1]:>9.5f} {top:>15.4f} {s[np.argmax(np.abs(V[:, 0]))]:>10.2f} "
              f"{np.abs(PHI).max():>10.3g}", flush=True)
