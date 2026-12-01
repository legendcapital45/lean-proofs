"""Separable representation of F2 for the (n,3) kernel (c = 1 after homogeneity):
   F2(a,b,c) = d_b^2 d_c^2 Delta_n(a,b,c) - sum_{k=0}^{2} C(2,k) [d_c^k s(c,a)] [d_c^{2-k} d_b^2 s(c,b)],
   s(c,x) = sqrt(Delta_n(c,x,x)) = (C-X) sqrt(Q1(C,X))   (cube roots: a = A^3, x = X^3, c = C^3).
At c = 1: Pol(alpha,beta), U_k(alpha), V_k(beta) are functions of one or two cube-root variables."""
import sympy as sp, functools
import kernel_n as KN
A, B, C = KN.A, KN.B, KN.C
@functools.lru_cache(None)
def parts(n):
    d = KN.build(n); Q1 = d["Q1"]
    def hn(x, y, z): return sum(x**i * y**j * z**(n - i - j) for i in range(n + 1) for j in range(n + 1 - i))
    binom = sp.binomial(n + 2, 2)
    Dp = hn(A**3, B**3, C**3) / binom - (A * B * C)**n
    db = lambda e: sp.diff(e, B) / (3 * B**2); dc = lambda e: sp.diff(e, C) / (3 * C**2)
    Pol = db(db(dc(dc(Dp))))
    sa = (C - A) * sp.sqrt(Q1.subs(KN.X, A)); sb = (C - B) * sp.sqrt(Q1.subs(KN.X, B))
    U = [sa, dc(sa), dc(dc(sa))]
    sbb = db(db(sb))
    V = [dc(dc(sbb)), dc(sbb), sbb]
    F2sep = Pol - sum(sp.binomial(2, k) * U[k] * V[k] for k in range(3))
    return dict(Pol=Pol, U=U, V=V, F2sep=F2sep, F2=d["F2"])
if __name__ == "__main__":
    import sys
    from mpmath import mp, mpf
    mp.dps = 40
    for n in [int(x) for x in sys.argv[1:]]:
        p = parts(n)
        f1 = sp.lambdify((A, B, C), p["F2"], "mpmath", cse=True); f2 = sp.lambdify((A, B, C), p["F2sep"], "mpmath", cse=True)
        err = max(abs(f1(mpf(a), mpf(b), mpf(c)) - f2(mpf(a), mpf(b), mpf(c))) for a, b, c in [(0.3, 0.6, 1), (0.1, 0.95, 1.2), (0.7, 0.71, 0.9), (0, 0.5, 1)])
        sizes = {k: sp.count_ops(v) if not isinstance(v, list) else [sp.count_ops(x) for x in v] for k, v in p.items() if k in ("Pol", "U", "V")}
        print(f"n={n}: max |F2 - separable| = {mp.nstr(err, 3)};  op counts {sizes}", flush=True)
