# Try to replace the fitted allocation by one with small denominators, then re-certify exactly.
import pickle, json, sys
from fractions import Fraction
import flint
from polys44 import ctx, one
import cert44b, cert44
d = pickle.load(open("fit_deg2.pkl", "rb")); basis = d["basis"]
def make(den):
    out = {}
    for k in ("Jh1", "B1", "Ah2", "B3", "Ah3"):
        out[k] = {f"{i},{j}": str(Fraction(float(c)).limit_denominator(den)) for (i, j), c in zip(basis, d[k])}
    return out
def to_polys(al):
    res = {}
    for k, dct in al.items():
        p = 0 * one
        for key, s in dct.items():
            i, j = map(int, key.split(",")); q = Fraction(s)
            p = p + ctx.from_dict({(i, j): flint.fmpq(q.numerator, q.denominator)})
        res[k] = p
    return res
for den in [4, 10, 20, 100]:
    al = make(den); json.dump(al, open(f"alloc44_den{den}.json", "w"), indent=1)
    print(f"--- denominators <= {den}:", al)
    ok = cert44b.run(f"alloc44_den{den}.json", 16)
    if ok: print(f"*** certified with denominators <= {den}"); break
