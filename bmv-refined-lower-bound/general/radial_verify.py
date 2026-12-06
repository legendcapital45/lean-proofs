"""High-precision recheck of one radial-monotonicity violation: (n,m) = (2,2), x = 0.01, delta = 1e-8 (Cha-Lee family).
120-digit arithmetic; f on a fine grid near the end of the path; checks f(0) = Tr e^H and f(1) = A_{2,2}(e^alpha, e^beta)."""
import mpmath as mp
from math import comb
import radial_check as RC          # reuses word_average, herm_fun, family (its main loop is not re-run: guarded below)
mp.mp.dps = 120
n, m = 2, 2
x, delta = mp.mpf("0.01"), mp.mpf("1e-8")
A, B = RC.family(x)
al = RC.herm_fun(A + delta * mp.eye(3), mp.log); be = RC.herm_fun(B + delta * mp.eye(3), mp.log)
H = n * al + m * be
E, Qh = mp.eigsy(H)
alH = Qh.T * al * Qh; beH = Qh.T * be * Qh
X0 = Qh * mp.diag([alH[i, i] for i in range(3)]) * Qh.T
Y0 = Qh * mp.diag([beH[i, i] for i in range(3)]) * Qh.T
Z = (al - X0) / m
print("commutator norm of X0,Y0:", mp.nstr(mp.mnorm(X0 * Y0 - Y0 * X0, 1), 3), "| ||H - (n X0 + m Y0)|| =", mp.nstr(mp.mnorm(H - n * X0 - m * Y0, 1), 3))
f = lambda s: RC.word_average(RC.herm_fun(X0 + m * s * Z, mp.exp), RC.herm_fun(Y0 - n * s * Z, mp.exp), n, m)
trH = sum(mp.e ** e for e in E)
print("f(0) =", mp.nstr(f(0), 15), " Tr e^H =", mp.nstr(trH, 15))
print("f(1) =", mp.nstr(f(1), 15), " A_22(e^alpha, e^beta) =", mp.nstr(RC.word_average(RC.herm_fun(al, mp.exp), RC.herm_fun(be, mp.exp), n, m), 15))
for s in ["0.5", "0.8", "0.9", "0.93", "0.95", "0.96", "0.97", "0.98", "0.99", "0.995", "1"]:
    print(f"  s = {s:>5}: f = {mp.nstr(f(mp.mpf(s)), 12)}")
