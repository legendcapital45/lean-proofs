"""EXACT verification for the theorem:
  For every d, every d x d PSD A with at most three distinct eigenvalues and every PSD B:
      A_{3,3}(A,B) >= Tr(AB)^3      (and, by symmetry, the same if B has at most three distinct eigenvalues).
Ingredients checked here, all in exact arithmetic (sympy rationals):
 (1) 10*Delta(x,y,z) = sum x^3 + sum_sym x^2 y - 9xyz equals h_3(x,y,z) - 10xyz, the n=m=3 Hagele coefficient times 10.
 (2) Polynomial identity: 10*Delta(a, a+b, a+g) = b^2 (w+b+3g) + g(g-b)(w+g+2b),  w = 5a.
     Hence 10*P_a(a+b, a+g) = b^2 (w+b+3g) + g(g-b)(w+g+2b-R) = b^2 * Q,  R = sqrt((w+g)(w+g+4b)),
     Q = w+b+3g + 4g(g-b)/(w+g+2b+R) > 0  (b <= g), using (w+g+2b-R)(w+g+2b+R) = 4b^2.
 (3) 2-point inequality  b*Q <= g*sqrt((w+4b)(w+4g))  via R >= w+g and the polynomial F = g^2(1-u) G >= 0
     (w = 1-gam, b = gam*u), with all Bernstein coefficients of G on [0,1]^2 nonnegative.
The matrix-to-kernel reduction (Schur-product certificate) is in the paper (Lemma + Proposition)."""
import sympy as sp
from math import comb
x, y, z, a, b, g, w, gam, u = sp.symbols("x y z a b g w gam u")
h3 = sum(x**i * y**j * z**(3 - i - j) for i in range(4) for j in range(4 - i))
D10 = x**3 + y**3 + z**3 + x*x*y + x*x*z + y*y*x + y*y*z + z*z*x + z*z*y - 9*x*y*z
ok1 = sp.expand(D10 - (h3 - 10*x*y*z)) == 0
lhs = sp.expand(D10.subs({x: a, y: a + b, z: a + g}, simultaneous=True))
rhs = sp.expand((b**2 * (w + b + 3*g) + g*(g - b)*(w + g + 2*b)).subs(w, 5*a))
ok2 = sp.expand(lhs - rhs) == 0
Rs = sp.symbols("R")
ok2b = sp.expand((w + g + 2*b - Rs)*(w + g + 2*b + Rs) - 4*b**2 - ((w + g)*(w + g + 4*b) - Rs**2)) == 0   # true when R^2 = (w+g)(w+g+4b)
W = 1 - gam; B = gam * u
F = sp.expand(gam**2 * (W + 4*B) * (W + 4*gam) * (W + gam + B)**2 - B**2 * ((W + B + 3*gam) * (W + gam + B) + 2*gam*(gam - B))**2)
G, rem = sp.div(sp.Poly(F, gam, u), sp.Poly(gam**2 * (1 - u), gam, u))
ok3a = rem.is_zero
dg, du = G.degree(gam), G.degree(u)
co = {(i, j): G.coeff_monomial(gam**i * u**j) for i in range(dg + 1) for j in range(du + 1)}
bern = [sum(sp.Rational(comb(k, i), comb(dg, i)) * sp.Rational(comb(l, j), comb(du, j)) * co[(i, j)] for i in range(k + 1) for j in range(l + 1))
        for k in range(dg + 1) for l in range(du + 1)]
ok3b = all(c >= 0 for c in bern)
print("(1) 10*Delta = h_3 - 10xyz:", ok1)
print("(2) closed form of 10*Delta(a,a+b,a+g):", ok2, "| conjugate identity:", ok2b)
print(f"(3) F = gam^2 (1-u) G exactly: {ok3a};  G has degree ({dg},{du}); all {len(bern)} Bernstein coefficients >= 0: {ok3b} (min {min(bern)})")
print("G =", G.as_expr())
print("ALL CHECKS PASS" if all([ok1, ok2, ok2b, ok3a, ok3b]) else "FAILED")
