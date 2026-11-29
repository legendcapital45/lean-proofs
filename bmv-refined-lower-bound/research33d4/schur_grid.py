"""Kernel version of the Schur certificate: solve the finite SDP with the eigenvalues = a whole grid of N points.
Feasible for the grid  =>  E_{n,3} holds for every d and every A whose eigenvalues lie in the grid (any multiplicities).
Watch the margin t as the grid is refined."""
import sys, numpy as np
import schur_sdp as S
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for lo, N in [(1e-2, 6), (1e-2, 10), (1e-2, 14), (1e-3, 14), (1e-2, 20), (1e-3, 24), (0.5, 12), (0.9, 12)]:
    a = np.geomspace(1, lo, N)
    st, tv = S.margin(n, a)
    print(f"n={n} grid N={N} on [{lo},1] (log-spaced): {st}, margin t = {tv if tv is None else format(tv, '+.4e')}", flush=True)
