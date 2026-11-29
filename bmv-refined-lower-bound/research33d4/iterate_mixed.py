"""Iterated mixed-derivative structure of the kernel K(x,y) = P_a(a+x, a+y) (n = 3), x,y >= 0, min/max form Kt(m,M).
Level 0: Kt.  At each level: jump rho_k(x) = (d_m - d_M) F(x,x) (diagonal delta density), smooth part F_{k+1} = d_m d_M F_k,
boundary values F_{k+1}(0, M).  If every rho_k >= 0 and the smooth parts vanish on the boundary, K = sum of iterated
Brownian-type PSD kernels.  Closed form check of 10P first."""
import sympy as sp
m, M, w, a, b, c = sp.symbols("m M w a b c", positive=True)
# clean closed form check: 10*Delta(a,b,c) = (b-a)^2 (a+b+3c) + (c-a)(c-b)(c+2a+2b)  for a<=b<=c
D10 = a**3 + b**3 + c**3 + a*a*b + a*a*c + b*b*a + b*b*c + c*c*a + c*c*b - 9*a*b*c
print("10 Delta == (b-a)^2(a+b+3c) + (c-a)(c-b)(c+2a+2b):", sp.expand(D10 - ((b-a)**2*(a+b+3*c) + (c-a)*(c-b)*(c+2*a+2*b))) == 0)
u = sp.sqrt(w + M); v = sp.sqrt(w + M + 4*m)
F = (m**2 * (w + m + 3*M) + sp.Rational(1, 2) * M * (M - m) * (v - u)**2) / 10     # = Kt(m,M), w = 5a
for k in range(4):
    jump = sp.simplify((sp.diff(F, m) - sp.diff(F, M)).subs(M, m))
    bnd = sp.simplify(F.subs(m, 0))
    print(f"level {k}: boundary F(0,M) = {bnd};   jump rho_{k}(x) = {sp.factor(jump)}", flush=True)
    F = sp.diff(F, m, M)
    vals = [float(F.subs({w: 1, m: mm, M: MM})) for mm, MM in [(0.1, 0.2), (0.5, 3), (1, 1.01), (0.01, 10), (2, 50)]]
    print(f"   smooth part F_{k+1} sample values (w=1): {[f'{x:+.3g}' for x in vals]}", flush=True)
