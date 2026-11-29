"""Symbolic structure of the kernel K~(m,M) (m <= M) and of its mixed derivative, n = 3, w = 5a.
10 K~ = m^2 (w + m + 3M) + M (M - m)(w + M + 2m) - M (M - m) R,   R = sqrt((w+M)(w+M+4m))."""
import sympy as sp
m, M, w = sp.symbols("m M w", nonnegative=True)
R = sp.sqrt((w + M) * (w + M + 4 * m))
K10 = m**2 * (w + m + 3 * M) + M * (M - m) * (w + M + 2 * m) - M * (M - m) * R
# check against direct definition at a sample point
a = sp.Rational(1); bb, cc = a + sp.Rational(1, 3), a + sp.Rational(5, 2)
Dd = lambda x, y, z: (x**3 + y**3 + z**3 + x*x*y + x*x*z + y*y*x + y*y*z + z*z*x + z*z*y - 9*x*y*z)
direct = Dd(a, bb, cc) - (cc - a) * (cc - bb) * sp.sqrt((cc + 4 * a) * (cc + 4 * bb))
print("closed form check:", sp.nsimplify(sp.simplify(K10.subs({w: 5 * a, m: bb - a, M: cc - a}) - direct)))
mixed = sp.simplify(sp.diff(K10, m, M))
print("10 * d_m d_M K~ =", mixed)
rho = sp.simplify((sp.diff(K10, m) - sp.diff(K10, M)).subs(M, m))
print("10 * rho(x) =", sp.factor(rho))
# rationalised: put the R-terms over R^3
num = sp.simplify(sp.together(mixed * R**3))
print("10 * d_m d_M K~ * R^3 =", sp.expand(num))
