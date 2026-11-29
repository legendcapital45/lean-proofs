"""PART (C): exact symbolic identities of the reduction  (n = m = 3).
 K(x,y) := P_a(a+x, a+y) = Kt(min, max),  w = 5a,
 10 Kt(m,M) = m^2 (w+m+3M) + (1/2) M (M-m) (sqrt(w+M+4m) - sqrt(w+M))^2 .
 K = int int [rho0 delta + F1],  F1 = int int [rho1 delta + F2]  (both vanish at the boundary), with
 rho0 = m sqrt((m+w)(5m+w))/5 >= 0,  rho1 = (17m^3+33m^2w+21mw^2+3w^3)/(5 (m+w)^{3/2} (5m+w)^{3/2}) > 0,
 F2 = 4 N(m,M,w) / (5 (M+w)^{3/2} (M+4m+w)^{7/2})."""
import sympy as sp
a, b, c, m, M, w, r, s, u, lam = sp.symbols("a b c m M w r s u lam", positive=True)
ok = {}
D10 = a**3 + b**3 + c**3 + a*a*b + a*a*c + b*b*a + b*b*c + c*c*a + c*c*b - 9*a*b*c
h3 = sum(a**i * b**j * c**(3 - i - j) for i in range(4) for j in range(4 - i))
ok["Delta_{3,3} = (h3 - 10abc)/10"] = sp.expand(D10 - (h3 - 10*a*b*c)) == 0
ok["10 Delta = (b-a)^2(a+b+3c) + (c-a)(c-b)(c+2a+2b)"] = sp.expand(D10 - ((b-a)**2*(a+b+3*c) + (c-a)*(c-b)*(c+2*a+2*b))) == 0
# sigma_c(a) sigma_c(b) * 10 = (c-a)(c-b) sqrt((c+4a)(c+4b)); with b = a+m, c = a+M, w = 5a: c+4a = w+M, c+4b = w+M+4m
Kt = (m**2*(w + m + 3*M) + sp.Rational(1, 2)*M*(M - m)*(sp.sqrt(w + M + 4*m) - sp.sqrt(w + M))**2) / 10
lhs = (D10.subs({b: a + m, c: a + M}, simultaneous=True) - M*(M - m)*sp.sqrt((w + M)*(w + M + 4*m)).subs(w, 5*a)) / 10
ok["Kt == Delta - sigma sigma"] = sp.simplify(sp.expand(lhs - Kt.subs(w, 5*a))) == 0
ok["Kt(0,M) = 0"] = sp.simplify(Kt.subs(m, 0)) == 0
rho0 = sp.simplify((sp.diff(Kt, m) - sp.diff(Kt, M)).subs(M, m))
ok["rho0 = m sqrt((m+w)(5m+w))/5"] = sp.simplify(rho0 - m*sp.sqrt((m + w)*(5*m + w))/5) == 0
F1 = sp.diff(Kt, m, M)
ok["F1(0,M) = 0"] = sp.simplify(F1.subs(m, 0)) == 0
rho1 = sp.simplify((sp.diff(F1, m) - sp.diff(F1, M)).subs(M, m))
rho1_claim = (17*m**3 + 33*m**2*w + 21*m*w**2 + 3*w**3) / (5*(m + w)**sp.Rational(3, 2)*(5*m + w)**sp.Rational(3, 2))
ok["rho1 closed form"] = sp.simplify(rho1 - rho1_claim) == 0
F2 = sp.diff(F1, m, M)
N = 42*M**2*m**2 + 15*M**2*m*w + M**2*w**2 + 18*M*m**3 + 78*M*m**2*w + 26*M*m*w**2 + 2*M*w**3 + 24*m**3*w + 34*m**2*w**2 + 11*m*w**3 + w**4
F2_claim = 4*N / (5*(M + w)**sp.Rational(3, 2)*(M + 4*m + w)**sp.Rational(7, 2))
ok["F2 closed form"] = sp.simplify(F2 - F2_claim) == 0
ok["homogeneity F2 (deg -1), rho1 (deg 0)"] = sp.simplify(F2_claim.subs({m: lam*m, M: lam*M, w: lam*w}, simultaneous=True) - F2_claim/lam) == 0 and \
                                             sp.simplify(rho1_claim.subs({m: lam*m, w: lam*w}, simultaneous=True) - rho1_claim) == 0
f = sp.Rational(24, 5)*r**2*(7 + 3*r)/(1 + 4*r)**sp.Rational(7, 2)
ok["w=0: F2 = f(m/M)/M"] = sp.simplify(F2_claim.subs(w, 0) - f.subs(r, m/M)/M) == 0
ok["w=0: rho1 = c0 = 17 sqrt5/125"] = sp.simplify(rho1_claim.subs(w, 0) - 17*sp.sqrt(5)/125) == 0
# log coordinates: T1(s,s+u) = Phi(w'=e^{-s}, u)  (numerical spot check of the homogeneity identity)
def T1(sv, tv):
    x, y = sp.exp(sv), sp.exp(tv); mm, MM = (x, y) if sv <= tv else (y, x)
    return (F2_claim.subs({m: mm, M: MM, w: 1})*sp.exp((sv + tv)/2)/sp.sqrt(rho1_claim.subs({m: x, w: 1})*rho1_claim.subs({m: y, w: 1})))
def Phi(wp, uv):
    y = sp.exp(uv); mm, MM = (y, 1) if uv <= 0 else (1, y)
    return (F2_claim.subs({m: mm, M: MM, w: wp})*sp.exp(uv/2)/sp.sqrt(rho1_claim.subs({m: 1, w: wp})*rho1_claim.subs({m: y, w: wp})))
errs = [abs(sp.N(T1(sp.Rational(sv), sp.Rational(sv) + sp.Rational(uv)) - Phi(sp.exp(-sp.Rational(sv)), sp.Rational(uv)), 30)) for sv, uv in [(0.3, -1.2), (-2, 3), (5, -7), (1, 0)]]
ok["T1(s,s+u) == Phi(e^{-s}, u)"] = max(errs) < 1e-25
for k_, v_ in ok.items(): print(f"  {k_}: {v_}")
print("PART (C) ALL IDENTITIES VERIFIED" if all(ok.values()) else "PART (C) FAILED")
