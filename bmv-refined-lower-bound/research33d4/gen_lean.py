"""Emit lean/BMVCert33d4.lean: Lean 4 (core) check that the five certificate polynomials of the dimension-four
theorem (G of Lemma 12; (ii), (iii), (v2), (v1) of Lemma 13) have all Bernstein coefficients >= 0 on [0,1]^2.
Integer form: dx! dy! b_kl = sum_{i<=k, j<=l} a_ij * k!(dx-i)!/(k-i)! * l!(dy-j)!/(l-j)!   (all integers)."""
import json, sympy as sp
from fractions import Fraction as Fr
polys = {}
g, u = sp.symbols("gam u")
G = sp.Poly(sp.sympify("gam**4*u**5 + gam**4*u**4 + 5*gam**4*u**3 - 7*gam**4*u**2 + 4*gam**3*u**4 + 8*gam**3*u**3 + 12*gam**3*u**2 - 6*gam**3*u + 6*gam**2*u**3 + 14*gam**2*u**2 + 13*gam**2*u - 3*gam**2 + 4*gam*u**2 + 8*gam*u + 2*gam + u + 1"), g, u)
polys["twoPoint"] = ({m: int(c) for m, c in G.terms()}, G.degree(g), G.degree(u))
cert = json.load(open("cert_four_values.json"))
for k in ("ii", "iii", "v2", "v1"):
    co = {tuple(int(t) for t in key.split(",")): sp.Rational(v) for key, v in cert[k]["poly"].items()}
    assert all(c.q == 1 for c in co.values())
    polys[k] = ({m: int(c) for m, c in co.items()}, cert[k]["degree"][0], cert[k]["degree"][1])
lines = ["/-", "BMVCert33d4.lean: Bernstein certificates for the dimension-four theorem (E_{3,3} for all 4x4 matrices).",
         "Checks that each certificate polynomial P(X,Y) (integer coefficients) has all Bernstein coefficients >= 0 on",
         "[0,1]^2, in the integer-scaled form dx! dy! b_kl = sum a_ij * k!(dx-i)!/(k-i)! * l!(dy-j)!/(l-j)!.",
         "The polynomials are produced by research33d4/theorem_four_values.py (exact SymPy); core Lean 4 only, native_decide.", "-/", "",
         "def fact : Nat → Nat", "  | 0 => 1", "  | n+1 => (n+1) * fact n", "",
         "/-- k!(d-i)!/(k-i)! as an integer (i ≤ k ≤ d). -/",
         "def wgt (d k i : Nat) : Int := Int.ofNat (fact k * fact (d - i) / fact (k - i))", "",
         "def bernScaled (cs : List (Nat × Nat × Int)) (dx dy k l : Nat) : Int :=",
         "  cs.foldl (fun acc (t : Nat × Nat × Int) =>",
         "    let (i, j, a) := t",
         "    if i ≤ k ∧ j ≤ l then acc + a * wgt dx k i * wgt dy l j else acc) 0", "",
         "def allNonneg (cs : List (Nat × Nat × Int)) (dx dy : Nat) : Bool :=",
         "  (List.range (dx+1)).all fun k => (List.range (dy+1)).all fun l => decide (0 ≤ bernScaled cs dx dy k l)", ""]
for name, (co, dx, dy) in polys.items():
    terms = ", ".join(f"({i}, {j}, {a})" for (i, j), a in sorted(co.items()))
    lines += [f"def poly_{name} : List (Nat × Nat × Int) := [{terms}]", "",
              f"theorem bernstein_{name} : allNonneg poly_{name} {dx} {dy} = true := by native_decide", ""]
open("../lean/BMVCert33d4.lean", "w").write("\n".join(lines))
print({k: (v[1], v[2], len(v[0])) for k, v in polys.items()})
