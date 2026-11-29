"""Explicit test of the word-wise inequality Re Tr(A^2B^2AB) >= Tr(AB)^3 and of E_{3,3} itself, using the
similarity form: A = G = e^{tX}, B = G^{-1/2} C G^{-1/2}, so that A^{1/2}BA^{1/2} = C and
Re Tr(A^2B^2AB) - Tr(AB)^3 = sum_{k!=l} (cosh(t(x_k-x_l)) - 1) Re(C_kl (C^2)_lk)."""
from mpmath import mp, matrix, mpf, exp, cosh
mp.dps = 60
def mm(*Ms):
    R = Ms[0]
    for M in Ms[1:]: R = R * M
    return R
def tr(M): return sum(M[i, i] for i in range(M.rows))
C = matrix([[1, 1, mpf("-0.1")], [1, 10, 1], [mpf("-0.1"), 1, 1]])
x = [-1, 0, 1]
for t in [1, 4, 6, 7, 8, 10]:
    G = matrix(3, 3); Gih = matrix(3, 3)
    for i in range(3): G[i, i] = exp(t * x[i]); Gih[i, i] = exp(-t * x[i] / 2)
    A = G; B = mm(Gih, C, Gih)
    T3 = tr(mm(A, B, A, B, A, B)); W = tr(mm(A, A, B, B, A, B)); A3B3 = tr(mm(A, A, A, B, B, B))
    F = A3B3 + 2 * W - 3 * T3
    formula = sum((cosh(t * (x[k] - x[l])) - 1) * (C[k, l] * (C * C)[l, k]) for k in range(3) for l in range(3) if k != l)
    print(f"t={t:2d}:  ReW - T3 = {mp.nstr(W - T3, 8):>14}  (formula {mp.nstr(formula, 8):>14})   F = TrA3B3 + 2ReW - 3T3 = {mp.nstr(F, 8)}   [T3 = {mp.nstr(T3, 6)}]")
