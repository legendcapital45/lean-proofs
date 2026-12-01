"""Complex-B version of the corner chart (corner.py): three-tier basis built from the complex edge roots W0c in the
7-variable complex model.  usage: corner_c.py Ya Yb ta tb [scs_eps]"""
import sys
from fractions import Fraction as Fr
import corner_point as CP, blowup_test as BT, complex_edges as CE
CP.model = CE.model; BT.W0 = CE.W0c
import corner
corner.LABEL = "complex"
if __name__ == "__main__":
    Ya, Yb, ta, tb = (Fr(x) for x in sys.argv[1:5]); e = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-7
    corner.run(Yb, box=(Ya, Yb, ta, tb), scs_eps=e)
