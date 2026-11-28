"""Exact polynomial data for E_{n,4}, 3x3:  Delta_n(a,b,c,d) = h_n(a,b,c,d)/C(n+3,3) - (abcd)^{n/4}.
Substitution x_i = X_i^k (k = 1 if 4|n, 2 if n = 2 mod 4, else 4) makes Delta_n a polynomial.
Coordinates in X-space: X1 = 1, X3 = 1 - V, X2 = 1 - V + V S, (S,V) in [0,1]^2.
All twelve Delta's are returned divided by V^2 (they vanish to order 2 at V = 0) and scaled by N = C(n+3,3)."""
import flint
from math import comb
def kof(n): return 1 if n % 4 == 0 else (2 if n % 4 == 2 else 4)
def build(n):
    ctx = flint.fmpq_mpoly_ctx.get(("S", "V"), "lex")
    S, V = ctx.gens(); one = ctx.from_dict({(0, 0): 1})
    k = kof(n); N = comb(n + 3, 3)
    X1, X3 = one, one - V; X2 = one - V + V * S
    x, y, z = X1**k, X2**k, X3**k
    def hn(*xs):
        c = [one] + [0 * one] * n
        for t in xs:
            for j in range(1, n + 1): c[j] = c[j] + t * c[j - 1]
        return c[n]
    g = k * n // 4
    Xs = {id(x): X1, id(y): X2, id(z): X3}
    def D(a, b, c, d, A, B, C, Dd):
        return hn(a, b, c, d) - N * (A * B * C * Dd)**g
    def ed(p, q):
        r = p / q; assert r * q == p, "non-exact"; return r
    spec = dict(c1=(1, 1, 2, 3), c2=(2, 2, 1, 3), c3=(3, 3, 1, 2), p12=(1, 1, 1, 2), p13=(1, 1, 1, 3), p21=(2, 2, 2, 1),
                p23=(2, 2, 2, 3), p31=(3, 3, 3, 1), p32=(3, 3, 3, 2), e12=(1, 1, 2, 2), e13=(1, 1, 3, 3), e23=(2, 2, 3, 3))
    lowx = {1: x, 2: y, 3: z}; capX = {1: X1, 2: X2, 3: X3}
    F = {}
    for name, idx in spec.items():
        P = D(*[lowx[i] for i in idx], *[capX[i] for i in idx])
        F[name] = ed(P, V * V)
    T = one - S
    for kk in ("p12", "p21", "e12"): F[kk + "r"] = ed(F[kk], T * T)
    for kk in ("p23", "p32", "e23"): F[kk + "r"] = ed(F[kk], S * S)
    return ctx, S, V, one, F, k, N
if __name__ == "__main__":
    import sys
    n = int(sys.argv[1])
    ctx, S, V, one, F, k, N = build(n)
    print(n, "k=", k, {kk: p.degrees() for kk, p in F.items() if kk in ("c1", "p23r", "e12r")})
