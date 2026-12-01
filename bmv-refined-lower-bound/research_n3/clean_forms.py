"""Cancellation-free forms of the 1-D functions: write g(T) = R(T, S) with S = sqrt(Q1(1,T)), reduce S^2 -> Q1(T),
and cancel common powers of T between numerator and denominator.  Result: g = (N0(T) + N1(T) S) / (D(T) S^j)."""
import sympy as sp, functools
import separable as Sep, kernel_n as KN
A, B, C, X = KN.A, KN.B, KN.C, KN.X
T, S = sp.symbols("T S", positive=True)
def clean(expr, var, n):
    Q1 = KN.build(n)["Q1"].subs({C: 1, X: T})
    e = expr.subs(var, T).subs(sp.sqrt(Q1), S)
    e = e.replace(lambda x: x.is_Pow and x.base == Q1, lambda x: S ** (2 * x.exp))
    num, den = sp.fraction(sp.together(e))
    def reduce_S(p):
        P = sp.Poly(sp.expand(p), S); out = 0
        for (k,), c in P.terms(): out += c * Q1 ** (k // 2) * S ** (k % 2)
        return sp.expand(out)
    num, den = reduce_S(num), reduce_S(den)
    # den should be of the form d(T) * S^j : separate the S-power
    Dp = sp.Poly(den, S)
    assert len(Dp.terms()) == 1, "denominator not monomial in S"
    (j,), dT = Dp.terms()[0]
    Np = sp.Poly(num, S); N0 = Np.coeff_monomial(1); N1 = Np.coeff_monomial(S)
    g = sp.gcd(sp.gcd(sp.Poly(N0, T), sp.Poly(N1, T)), sp.Poly(dT, T)) if N1 != 0 else sp.gcd(sp.Poly(N0, T), sp.Poly(dT, T))
    N0 = sp.cancel(N0 / g.as_expr()); N1 = sp.cancel(N1 / g.as_expr()); dT = sp.cancel(dT / g.as_expr())
    return sp.expand(N0), sp.expand(N1), sp.factor(dT), j, Q1
@functools.lru_cache(None)
def forms(n):
    p = Sep.parts(n); out = {}
    for k in range(3):
        out[f"V{k}"] = clean(p["V"][k].subs(C, 1), B, n)
        out[f"U{k}"] = clean(p["U"][k].subs(C, 1), A, n)
    return out
if __name__ == "__main__":
    import sys
    from mpmath import mp, mpf, sqrt
    mp.dps = 40
    n = int(sys.argv[1]); F = forms(n); p = Sep.parts(n)
    for name, (N0, N1, dT, j, Q1) in F.items():
        k = int(name[1]); orig = (p["V"][k] if name[0] == "V" else p["U"][k]).subs(C, 1)
        var = B if name[0] == "V" else A
        fo = sp.lambdify(var, orig, "mpmath"); 
        fc = sp.lambdify(T, (N0 + N1 * sp.sqrt(Q1)) / (dT * sp.sqrt(Q1) ** j), "mpmath")
        err = max(abs(fo(mpf(t)) - fc(mpf(t))) for t in ("0.01", "0.3", "0.77", "0.999"))
        print(f"{name}: denominator d(T) = {dT}, S-power {j}; deg N0 {sp.degree(N0, T)}, deg N1 {sp.degree(N1, T) if N1 != 0 else '-'}; max |orig - clean| = {mp.nstr(err, 3)}", flush=True)

@functools.lru_cache(None)
def rho_form(n):
    """rho1hat(tau) = rho1(a = tau^3; b = 1) in clean form (variable T = tau)."""
    r = KN.build(n)["rho1"].subs(B, 1)
    return clean(r, A, n)
@functools.lru_cache(None)
def kappa_form(n):
    """g(beta) = F2hat(0, beta) = Pol(0,beta) - sum_k C(2,k) U_k(0) V_k(beta), clean form, with the factor beta^(2) split off:
       returns (m, N0r, N1r, dT, j, Q1) with g = beta^m * (N0r + N1r S)/(dT S^j)."""
    p = Sep.parts(n)
    g = (p["Pol"] - sum(sp.binomial(2, k) * p["U"][k] * p["V"][k] for k in range(3))).subs({C: 1, A: 0})
    N0, N1, dT, j, Q1 = clean(g, B, n)
    m = 0
    iszero = lambda e: sp.simplify(sp.radsimp(sp.expand(e))) == 0
    while iszero(N0.subs(T, 0)) and iszero(N1.subs(T, 0)):
        N0 = sp.expand(sp.cancel(N0 / T)); N1 = sp.expand(sp.cancel(N1 / T)); m += 1
    return m, N0, N1, dT, j, Q1
