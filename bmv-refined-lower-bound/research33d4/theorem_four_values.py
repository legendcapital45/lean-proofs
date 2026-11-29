"""EXACT verification of:  THEOREM.  For every d and all d x d PSD A, B: if A (or B) has at most FOUR distinct eigenvalues,
then A_{3,3}(A,B) >= Tr(AB)^3.  In particular E_{3,3} and L_{3,3} hold for all 4 x 4 matrices.
Proof structure (paper, Section 'Toward dimension four'):
  Schur-product certificate (Lemma) with the explicit kernel P_a(b,c) = Delta(a,b,c) - sigma_c(a) sigma_c(b);
  with <= 4 eigenvalue values only 2- and 3-point kernel matrices occur;
  2-point: closed form + Bernstein certificate of G   (theorem_three_values.py);
  3-point: correlations rho satisfy (ii) rho13 <= rho12, (iii) rho13 <= rho23, and theta = arccos rho is concave in
           log-coordinates in each argument (v1, v2), giving the spherical triangle inequalities, hence PSD.
Each of (ii), (iii), (v1), (v2) is reduced EXACTLY (square roots R, S eliminated) to one polynomial on [0,1]^2 whose
Bernstein coefficients are all >= 0, with a denominator of known sign.  Polynomials are written to cert_four_values.json."""
import json, subprocess, sys, sympy as sp
import cond_all as C
from bern_tools import X, Y, poly_coeffs, bern, certify_nonneg
r = subprocess.run([sys.executable, "theorem_three_values.py"], capture_output=True, text=True)
ok2 = "ALL CHECKS PASS" in r.stdout
print("2-point certificate (theorem_three_values.py):", "PASS" if ok2 else "FAIL")
QM = sp.Rational(2237, 1000)
q = 1 + (QM - 1) * X; bb = (q**2 - 1) / 4; gg = bb + (1 - bb) * Y; ww = 1 - gg
out = {}; allok = ok2
for name in ("ii", "iii", "v2", "v1"):
    e = C.cond[name]()
    nS, dS = C.reduce_sqrt(e, C.S, C.S2)
    assert sp.Poly(nS, C.S).degree() == 0 and sp.Poly(dS, C.S).degree() == 0, "S not eliminated"
    nR, dR = C.reduce_sqrt(nS / dS, C.R, C.R2)
    sub = {C.w: ww, C.b: bb, C.g: gg, C.R: q}
    num, den = sp.fraction(sp.together(sp.together(nR.subs(sub, simultaneous=True)) / sp.together(dR.subs(sub, simultaneous=True))))
    num = sp.expand(num); lead, facs = sp.factor_list(num)
    core = sp.Integer(1)
    for f, m in facs: core *= f**m
    # sign of the denominator on [0,1]^2: product of factors; check each factor's sign via Bernstein (or squares)
    dlead, dfacs = sp.factor_list(sp.factor(den))
    dsign_ok = True; dsign = sp.sign(dlead)
    for f, m in dfacs:
        if m % 2 == 0: continue
        co, dx, dy = poly_coeffs(f); bc = bern(co, dx, dy).values()
        if all(c >= 0 for c in bc): pass
        elif all(c <= 0 for c in bc): dsign = -dsign
        else: dsign_ok = False
    target = sp.expand(sp.sign(lead) * dsign * core)      # must be >= 0 for the condition (num/den >= 0)
    okb, bad, deg = certify_nonneg(target, maxdepth=12)
    good = dsign_ok and not bad
    allok &= good
    out[name] = {"degree": list(deg), "boxes": okb, "poly": {f"{i},{j}": str(c) for (i, j), c in sp.Poly(target, X, Y).terms()}}
    print(f"({name}) denominator sign determined: {dsign_ok}; certificate polynomial degree {deg}: all Bernstein coefficients >= 0 on {okb} box(es): {not bad}")
json.dump(out, open("cert_four_values.json", "w"))
print("ALL CHECKS PASS" if allok else "FAILED")
