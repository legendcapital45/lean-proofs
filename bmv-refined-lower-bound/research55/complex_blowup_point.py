"""Pointwise blown-up margins near both edges for the complex model."""
import sys
from fractions import Fraction as Fr
import blowup_test as BT, strip as ST, sos_cert as SC, blowup_point as BP, edge1 as E1, complex_edges as CE
model = SC.Model("complex")
BT.W0 = CE.W0c; b0, E0 = ST.setup(model)
print("edge 0 blocks (W0, W1):", {k: (len(a), len(b)) for k, (a, b) in b0.items()}, flush=True)
for (S, V) in [(Fr(1, 32), Fr(1, 4)), (Fr(1, 256), Fr(1, 4)), (Fr(0), Fr(1, 4)), (Fr(1, 32), Fr(3, 4))]:
    st, m = BP.margin(b0, E0, S, V); print(f"  edge y=z: S={float(S):.4f} V={V}: margin {m if m is None else format(float(m), '.4f')}", flush=True)
BT.W0 = CE.W0pc; b1, E1c = ST.setup(model)
print("edge 1 blocks (W0', W1'):", {k: (len(a), len(b)) for k, (a, b) in b1.items()}, flush=True)
for (T, V) in [(Fr(1, 32), Fr(1, 4)), (Fr(1, 256), Fr(1, 4)), (Fr(0), Fr(1, 4)), (Fr(1, 32), Fr(3, 4))]:
    m = E1.margin1(b1, E1c, 1 - T, V); print(f"  edge y=x: 1-S={float(T):.4f} V={V}: margin {m if m is None else format(float(m), '.4f')}", flush=True)
