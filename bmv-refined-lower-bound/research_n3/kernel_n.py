"""Exact symbolic construction of the (n,3) kernel structure in cube-root variables.
 a = A^3, b = B^3, c = C^3 (A < B <= C).  Delta_n(x,y,z) = h_n(x,y,z)/binom(n+2,2) - (xyz)^{n/3}.
 Delta_n(C^3,X^3,X^3) = (C-X)^2 Q1(C,X)  (exact polynomial division), so sigma_c(x) = (C-X) sqrt(Q1(C,X)).
 P(b,c) = Delta_n(a,b,c) - (C-A)(C-B) sqrt(Q1(C,A) Q1(C,B))   (analytic across b = c).
 d/db = (1/(3B^2)) d/dB,  d/dc = (1/(3C^2)) d/dC.
 rho0 = (d_b - d_c) P |_{c=b};  F1 = d_b d_c P;  rho1 = (d_b - d_c) F1 |_{c=b};  F2 = d_b d_c F1."""
import sympy as sp, functools
A, B, C, X = sp.symbols("A B C X", positive=True)
@functools.lru_cache(None)
def build(n):
    def hn(x, y, z): return sum(x**i * y**j * z**(n - i - j) for i in range(n + 1) for j in range(n + 1 - i))
    binom = sp.binomial(n + 2, 2)
    Dp = lambda x, y, z: hn(x**3, y**3, z**3) / binom - (x*y*z)**n          # Delta_n in cube roots (polynomial)
    num = sp.Poly(sp.expand(Dp(C, X, X) * binom), C, X)
    Q1, rem = sp.div(num, sp.Poly((C - X)**2, C, X)); assert rem.is_zero
    Q1 = Q1.as_expr() / binom
    Q1C = lambda x: Q1.subs(X, x)
    P = Dp(A, B, C) - (C - A) * (C - B) * sp.sqrt(Q1C(A) * Q1C(B))
    db = lambda e: sp.diff(e, B) / (3 * B**2); dc = lambda e: sp.diff(e, C) / (3 * C**2)
    rho0 = (db(P) - dc(P)).subs(C, B)
    F1 = db(dc(P))
    rho1 = (db(F1) - dc(F1)).subs(C, B)
    F2 = db(dc(F1))
    return dict(P=P, rho0=rho0, F1=F1, rho1=rho1, F2=F2, Q1=Q1)
def numeric(n):
    d = build(n)
    f = {k: sp.lambdify((A, B, C), v, "mpmath") for k, v in d.items() if k in ("P", "F1", "F2")}
    f["rho0"] = sp.lambdify((A, B), d["rho0"], "mpmath"); f["rho1"] = sp.lambdify((A, B), d["rho1"], "mpmath")
    return f
if __name__ == "__main__":
    import sys, time
    from mpmath import mp, mpf, cbrt, sqrt
    mp.dps = 30
    for n in [int(x) for x in sys.argv[1:]]:
        t0 = time.time(); f = numeric(n)
        cr = lambda v: cbrt(mpf(v))
        a = mpf(1)
        print(f"n={n} built in {time.time()-t0:.0f}s", flush=True)
        print("  rho0(b), b-a = 0.1, 1, 10:", [mp.nstr(f["rho0"](cr(a), cr(a + mpf(x))), 6) for x in ("0.1", "1", "10")])
        print("  rho1(b), b-a = 0.01, 0.1, 1, 10:", [mp.nstr(f["rho1"](cr(a), cr(a + mpf(x))), 6) for x in ("0.01", "0.1", "1", "10")])
        print("  F1 at b -> a (m = 1e-9), c - a = 0.5, 2:", [mp.nstr(f["F1"](cr(a), cr(a + mpf('1e-9')), cr(a + mpf(x))), 6) for x in ("0.5", "2")])
        if n == 3:
            w = 5; x = mpf(1)
            print(f"  exact n=3 (a=1, x=1): rho0 = {mp.nstr(x*sqrt((x+w)*(5*x+w))/5, 8)}, rho1 = {mp.nstr((17*x**3+33*x**2*w+21*x*w**2+3*w**3)/(5*((x+w)*(5*x+w))**1.5), 8)}")
