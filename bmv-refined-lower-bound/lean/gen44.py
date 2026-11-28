# Emit the Lean literals for the allocation (scaled by 12 -> integers) from certificates/c44/alloc44.json
import json
from fractions import Fraction
al = json.load(open("../certificates/c44/alloc44.json"))
out = []
for k in ("Jh1", "B1", "Ah2", "B3", "Ah3"):
    terms = []
    for key, s in al[k].items():
        i, j = map(int, key.split(",")); c = Fraction(s) * 12
        assert c.denominator == 1
        if c != 0: terms.append(f"monomial ({int(c)}) {i} {j}")
    out.append(f"/-- 12·{k} -/\ndef a{k} : Poly := sumP [{', '.join(terms)}]")
print("\n".join(out))
