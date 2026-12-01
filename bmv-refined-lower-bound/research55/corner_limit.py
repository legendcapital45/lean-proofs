"""Pointwise three-tier margins of the real corner certificate as y -> 0 (does the limit stay strictly feasible?)."""
from fractions import Fraction as Fr
import corner_point as CP
T = CP.tiers()
for Y in (Fr(1, 32), Fr(1, 128), Fr(1, 512), Fr(1, 2048)):
    out = []
    for t in (Fr(1, 2), Fr(1, 20), Fr(19, 20)):
        y = Y * Y; z = (1 - t) * y
        m = CP.margin(T, y, z); out.append(f"t={float(t):.2f}: {m if m is None else format(m, '+.3e')}")
    print(f"Y={float(Y):.5f} (y={float(Y*Y):.2e}): " + "; ".join(out), flush=True)
