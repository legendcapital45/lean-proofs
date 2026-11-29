import sympy as sp
m, M, w, s = sp.symbols("m M w s", positive=True)
R = sp.sqrt((w + M) * (w + M + 4 * m))
g = M * (M - m) * R
gmM = sp.diff(g, m, M)
P3 = sp.simplify(sp.expand(gmM * R**3))
print("R^3 * d_m d_M [M(M-m)R] =", sp.factor(P3))
total = sp.simplify(2*m + 2*M - w - gmM)       # = 10 * d_m d_M K~
print("10 * mixed:  (2m + 2M - w) - [", sp.factor(P3), "] / R^3")
# in terms of s = w + M:
P3s = sp.factor(sp.expand(P3.subs(w, s - M)))
print("with s = w+M:", P3s)
