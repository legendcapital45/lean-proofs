"""Side-split Schur certificate (each triangle charged only to its smallest and largest vertex) on grids."""
import sys, numpy as np
import schur_sdp as S
for n in (3, 4):
    for lo, N in [(1e-2, 6), (1e-2, 10), (1e-2, 16), (1e-3, 16), (0.5, 10)]:
        a = np.geomspace(1, lo, N)
        st, tv = S.margin(n, a, side_split=True)
        st2, tv2 = S.margin(n, a, side_split=False)
        print(f"n={n} grid N={N} on [{lo},1]: side-split {st} t={tv if tv is None else format(tv, '+.3e')}   | general t={tv2 if tv2 is None else format(tv2, '+.3e')}", flush=True)
