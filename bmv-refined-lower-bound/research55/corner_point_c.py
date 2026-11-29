"""Complex-B corner test: three-tier basis (W0c, St*W1', St*y^{3/2}*W1b) in the 7-variable complex model."""
import sys
from fractions import Fraction as Fr
import corner_point as CP, blowup_test as BT, complex_edges as CE
CP.model = CE.model; BT.W0 = CE.W0c
if __name__ == "__main__":
    T = CP.tiers(); print("complex tiers per block (W0, W1', W1b):", {k: (len(a), len(b), len(c)) for k, (a, b, c) in T.items()}, flush=True)
    for (y, z) in [(Fr(1, 8), 0), (Fr(1, 16), 0), (Fr(1, 32), 0), (Fr(1, 16), Fr(1, 32)), (Fr(1, 64), Fr(1, 256)), (Fr(1, 5), 0), (Fr(1, 4), Fr(1, 8))]:
        m = CP.margin(T, y, Fr(z)); print(f"  (y,z)=({y},{z}): complex three-tier margin {m if m is None else format(m, '+.3e')}", flush=True)
