"""Exact strip certificates next to the tight edges for COMPLEX B (7-variable model l31 = u31 + i v31).
Same construction as strip_edge.py (polynomial Gram in (t,V), Bernstein PSD, exact projection, exact LDL^T),
with the complex edge square roots of complex_edges.py: W0c (edge 0, y = z) and W0pc (edge 1, y = x).
usage: python strip_edge_c.py EDGE H V0 V1 [V0 V1 ...]"""
import sys
from fractions import Fraction as Fr
import strip_edge as SE, strip as ST, blowup_test as BT, complex_edges as CE
def setup_c(edge):
    saved = BT.W0; BT.W0 = CE.W0c if edge == 0 else CE.W0pc
    try: return ST.setup(CE.model)
    finally: BT.W0 = saved
SE.setup = setup_c; SE.LABEL = "complex"
if __name__ == "__main__":
    edge = int(sys.argv[1]); h = Fr(sys.argv[2]); vs = sys.argv[3:]
    for a, b in zip(vs[0::2], vs[1::2]): SE.run(edge, h, Fr(a), Fr(b))
