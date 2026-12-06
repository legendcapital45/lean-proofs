"""Test of radial monotonicity (paper, Reductions (ii)) on the Cha-Lee family, in 60-digit arithmetic.

alpha = log(A_x + delta I), beta = log(B_x + delta I) (A_x, B_x as in Cha-Lee arXiv:2603.19927). H = n alpha + m beta;
X0, Y0 = pinchings of alpha, beta in the eigenbasis of H (simple spectrum here); Z = (alpha - X0)/m.
f(s) = A_{n,m}(exp(X0 + m s Z), exp(Y0 - n s Z)),  f(0) = Tr e^H,  f(1) = A_{n,m}(e^alpha, e^beta).
Radial monotonicity claims f is nondecreasing on [0,1]. Also reports E_{n,m} and L_{n,m} at s = 1.
usage:  python radial_check.py
"""
import mpmath as mp
from math import comb
mp.mp.dps = 60

def word_average(X, Y, n, m):
    N = n + m; d = X.rows
    cur = [mp.eye(d)]
    for _ in range(N):
        new = [mp.zeros(d, d) for _ in range(len(cur) + 1)]
        for k, C in enumerate(cur):
            new[k] += C * X; new[k + 1] += C * Y
        cur = new
    return sum(cur[m][i, i] for i in range(d)) / comb(N, m)

def herm_fun(M, f):
    E, Q = mp.eigsy(M)
    return Q * mp.diag([f(e) for e in E]) * Q.T

def family(x):
    A = mp.matrix([[1, 0, 0], [0, x, -x], [0, -x, x]])
    B = mp.matrix([[x, -x, 0], [-x, x, 0], [0, 0, 1]])
    return A, B

if __name__ == "__main__":
    for (n, m) in [(2, 2), (3, 3), (4, 4), (5, 5), (3, 2)]:
        for x in [mp.mpf("0.01"), mp.mpf("0.0001")]:
            for delta in [mp.mpf("1e-3"), mp.mpf("1e-8")]:
                A, B = family(x)
                al = herm_fun(A + delta * mp.eye(3), mp.log); be = herm_fun(B + delta * mp.eye(3), mp.log)
                H = n * al + m * be
                E, Qh = mp.eigsy(H)
                alH = Qh.T * al * Qh; beH = Qh.T * be * Qh
                X0 = Qh * mp.diag([alH[i, i] for i in range(3)]) * Qh.T
                Y0 = Qh * mp.diag([beH[i, i] for i in range(3)]) * Qh.T
                Z = (al - X0) / m
                ss = [mp.mpf(k) / 40 for k in range(41)]
                fs = [word_average(herm_fun(X0 + m * s * Z, mp.exp), herm_fun(Y0 - n * s * Z, mp.exp), n, m) for s in ss]
                steps = [fs[k + 1] - fs[k] for k in range(40)]
                worst = min(range(40), key=lambda k: steps[k] / abs(fs[k]))
                trH = sum(mp.e ** e for e in E)
                Ae = word_average(herm_fun(al, mp.exp), herm_fun(be, mp.exp), n, m)
                Ap = herm_fun(herm_fun(A + delta * mp.eye(3), lambda t: t ** (mp.mpf(n) / m)), lambda t: t)
                Bp = B + delta * mp.eye(3)
                Ent = sum(((Ap * Bp) ** m)[i, i] for i in range(3))
                print(f"(n,m)=({n},{m}) x={mp.nstr(x,2)} delta={mp.nstr(delta,2)}: f(0)=Tr e^H={mp.nstr(fs[0],6)}, f(1)={mp.nstr(fs[-1],6)}; "
                      f"min relative step {mp.nstr(steps[worst]/abs(fs[worst]),3)} at s={mp.nstr(ss[worst],3)} "
                      f"({'monotone' if min(steps) >= 0 else 'NOT MONOTONE'}); L: A-Tr e^H = {mp.nstr(Ae-trH,4)}; "
                      f"E: A-Tr(A^(n/m)B)^m = {mp.nstr(Ae-Ent,4)}", flush=True)
