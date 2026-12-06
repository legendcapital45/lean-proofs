"""Exact test of refinement monotonicity  A_{n,m}(A,B) >= A_{2n,2m}(A^{1/2},B^{1/2})  on the Cha-Lee family.

A = P + eps U, B = eps V + Q (rank-one projections P = e1, U = (0,-1,1)/sqrt2, V = (1,-1,0)/sqrt2, Q = e3, from
Cha-Lee arXiv:2603.19927, Section 2, with eps = 2x).  Since P, U (and V, Q) are orthogonal projections,
A^{1/2} = P + sqrt(eps) U and B^{1/2} = sqrt(eps) V + Q exactly. With eps = r^2, r rational, everything is rational.

A_{n,m}(X,Y) = [t^m] Tr (X + tY)^{n+m} / binom(n+m, m)   (all words with n X's and m Y's, each counted once).
usage:  python refinement_check.py
"""
from fractions import Fraction as F
from math import comb

def mat(rows): return [[F(x) for x in r] for r in rows]
def add(X, Y): return [[X[i][j] + Y[i][j] for j in range(3)] for i in range(3)]
def scal(c, X): return [[c * X[i][j] for j in range(3)] for i in range(3)]

P = mat([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
U = mat([[0, 0, 0], [0, F(1, 2), F(-1, 2)], [0, F(-1, 2), F(1, 2)]])
V = mat([[F(1, 2), F(-1, 2), 0], [F(-1, 2), F(1, 2), 0], [0, 0, 0]])
Q = mat([[0, 0, 0], [0, 0, 0], [0, 0, 1]])

def word_average(X, Y, n, m):
    """[t^m] Tr (X + tY)^(n+m) / C(n+m, m), by powering the matrix polynomial X + tY (coefficients in t)."""
    N = n + m
    # poly: list over degree d of 3x3 matrices
    cur = [[[F(int(i == j)) for j in range(3)] for i in range(3)]]       # identity, degree 0
    for _ in range(N):
        new = [[[F(0)] * 3 for _ in range(3)] for _ in range(len(cur) + 1)]
        for d, C in enumerate(cur):
            for i in range(3):
                for k in range(3):
                    c = C[i][k]
                    if c == 0: continue
                    for j in range(3):
                        new[d][i][j] += c * X[k][j]
                        new[d + 1][i][j] += c * Y[k][j]
        cur = new
    return sum(cur[m][i][i] for i in range(3)) / comb(N, m)

for (n, m) in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (3, 2), (4, 3)]:
    for r in [F(1, 2), F(1, 10), F(1, 100)]:
        eps = r * r
        A, B = add(P, scal(eps, U)), add(scal(eps, V), Q)
        Ah, Bh = add(P, scal(r, U)), add(scal(r, V), Q)
        lhs = word_average(A, B, n, m)            # A_{n,m}(A, B)
        rhs = word_average(Ah, Bh, 2 * n, 2 * m)  # A_{2n,2m}(A^{1/2}, B^{1/2})
        print(f"(n,m)=({n},{m}) eps={eps}: A_nm(A,B) = {float(lhs):.6e}, A_2n2m(A^1/2,B^1/2) = {float(rhs):.6e}, "
              f"difference {float(lhs - rhs):+.3e}  {'OK' if lhs >= rhs else 'FAILS'}", flush=True)
