"""PART (C_n): exact facts and explicit constants for the (n,3) kernel proof.  Writes consts_n{n}.json.

 (C1) Q1(1,T) has positive coefficients (exact), so Q1 > 0 on [0,1]: sigma_c(x) = (C-X) sqrt(Q1(C,X)) is smooth.
      [Structural facts used in the README, checked here numerically at random points (40 digits):
       P(a;a,c) = 0 and F1(a;a,c) = 0 (symmetry of Delta_n);  rho0 = sigma_b(a) * (2/(3B^2)) sqrt(Q1(B,B)) >= 0.]
 (C2) c_min <= rho1hat(tau) on [0,1]  (interval cells, first-order mean-value form).
 (C3) the power series of P(A,B,1) = Delta_n(A^3,B^3,1) - s(A) s(B), s(X) = (1-X) sqrt(Q1(1,X)), has no monomial of
      total degree < 2n (exact sympy series).  Hence (termwise differentiation, homogeneity)
        F2hat(alpha,beta) = sum_{i+j >= 2n} p_ij c(i,j) alpha^i beta^(j-6),
        c(i,j) = [(3n-i-j)(3n-i-j-3)/9] [j(j-3)/9],
      and Cauchy's estimate on the polydisc |A|,|B| <= r gives, for 0 <= alpha <= beta <= beta0 < r,
        |F2hat| <= M_small beta^{2(n-3)},  M_small = M_r sum_{N >= 2n} r^{-N} beta0^{N-2n} C_N,  C_N = sum_{i+j=N} |c(i,j)|,
      with the explicit torus bound  |P| <= M_r = h_n(r^3,r^3,1)/C + r^{2n} + (sum_k (k+1) r^{3k} + C r^{2n})/C
      (C = binom(n+2,2)), valid since Re(C Delta_n(1,X^3,X^3)) >= 1 - sum_{k>=1}(k+1) r^{3k} - C r^{2n} > 0 on |X| <= r.
 (C4) |F2hat(alpha,beta)| <= M_box beta^{2(n-3)} for beta in [beta0, 1], 0 <= alpha <= beta (interval boxes).
 M = max(M_small, M_box).
usage: python partC_n.py n"""
import sys, json, time, random, numpy as np, sympy as sp
from fractions import Fraction as Fr
from ivec import IV
from dualiv import Dual
import rig, kernel_n as KN

R_POLY, BETA0 = Fr(1, 2), Fr(1, 4)


def c_ij(n, i, j):
    k = 3 * n - i - j
    return Fr(k * (k - 3), 9) * Fr(j * (j - 3), 9)


def mean_value(fun, lo, hi):
    """enclosure of fun over [lo,hi] (arrays) by the mean-value form, fun works on IV and on Dual (1 variable)"""
    mid = (lo + hi) / 2
    vm = fun(IV.point(mid))
    box = fun(Dual(IV(lo, hi), (IV.point(np.ones_like(lo)),)))
    return vm + box.g[0] * IV(-(hi - lo) / 2, (hi - lo) / 2)


if __name__ == "__main__":
    n = int(sys.argv[1]); t0 = time.time()
    Cb = sp.binomial(n + 2, 2)
    # (C1)
    d = KN.build(n); Q1 = d["Q1"]
    co = sp.Poly(sp.expand(Q1.subs(KN.C, 1) * Cb), KN.X).all_coeffs()
    ok1 = all(c > 0 for c in co)
    print(f"(C1) Q1(1,T)*binom(n+2,2) = {co} (high->low): all coefficients > 0: {ok1}", flush=True)
    from mpmath import mp, mpf
    mp.dps = 40
    fP = sp.lambdify((KN.A, KN.B, KN.C), d["P"], "mpmath"); fF1 = sp.lambdify((KN.A, KN.B, KN.C), d["F1"], "mpmath", cse=True)
    fr0 = sp.lambdify((KN.A, KN.B), d["rho0"], "mpmath", cse=True)
    Q1f = sp.lambdify((KN.C, KN.X), Q1, "mpmath")
    random.seed(1); e1 = e2 = e3 = mpf(0)
    for _ in range(20):
        a, c = sorted([mpf(random.random()), mpf(random.random()) + 1])
        e1 = max(e1, abs(fP(a, a, c))); e2 = max(e2, abs(fF1(a, a, c)))
        b = a + mpf(random.random())
        e3 = max(e3, abs(fr0(a, b) - (b - a) * mp.sqrt(Q1f(b, a)) * 2 / (3 * b ** 2) * mp.sqrt(Q1f(b, b))))
    print(f"(C1) numeric checks (40 digits): max|P(a;a,c)| = {mp.nstr(e1, 3)}, max|F1(a;a,c)| = {mp.nstr(e2, 3)}, "
          f"max|rho0 - sigma_b(a)(2/(3B^2))sqrt(Q1(B,B))| = {mp.nstr(e3, 3)}", flush=True)
    # (C2) c_min
    M = rig.rmodel(n)
    NC = 4096; lo = np.arange(NC) / NC; hi = (np.arange(NC) + 1) / NC
    enc = mean_value(M.rho1hat, lo, hi)
    cmin_f = float(enc.lo.min())
    c_min = Fr(cmin_f).limit_denominator(10 ** 6)
    if c_min > Fr(cmin_f): c_min -= Fr(1, 10 ** 6)
    ok2 = c_min > 0
    print(f"(C2) rho1hat >= {cmin_f:.6f} on [0,1] ({NC} cells): c_min = {c_min}  > 0: {ok2}", flush=True)
    # (C3) power series of P(A,B,1): no monomial of degree < 2n
    X = sp.symbols("X")
    q1 = Q1.subs({KN.C: 1, KN.X: X})
    sser = sp.series((1 - X) * sp.sqrt(q1), X, 0, 2 * n).removeO()
    scoef = [sp.nsimplify(sp.expand(sser).coeff(X, k)) for k in range(2 * n)]
    Aa, Bb = sp.symbols("Aa Bb")
    hpart = sum(Aa ** (3 * i) * Bb ** (3 * j) for i in range(n + 1) for j in range(n + 1 - i)) / Cb
    low = sp.expand(hpart - sum(scoef[i] * scoef[j] * Aa ** i * Bb ** j for i in range(2 * n) for j in range(2 * n - i)))
    bad = [(i, j) for i in range(2 * n) for j in range(2 * n - i) if sp.simplify(low.coeff(Aa, i).coeff(Bb, j)) != 0]
    ok3 = not bad
    print(f"(C3) P(A,B,1): all monomials of total degree < {2*n} vanish (exact): {ok3}  {bad if bad else ''}", flush=True)
    r, b0 = R_POLY, BETA0
    reX = 1 - sum((k + 1) * r ** (3 * k) for k in range(1, n + 1)) - int(Cb) * r ** (2 * n)
    Mr = sum((k + 1) * r ** (3 * k) for k in range(n + 1)) / int(Cb) + r ** (2 * n) + (sum((k + 1) * r ** (3 * k) for k in range(n + 1)) + int(Cb) * r ** (2 * n)) / int(Cb)
    tot, Nmax = Fr(0), 600
    for Nn in range(2 * n, Nmax + 1):
        CN = sum(abs(c_ij(n, i, Nn - i)) for i in range(Nn + 1))
        tot += CN * b0 ** (Nn - 2 * n) / r ** Nn
    # tail N > Nmax: C_N <= (N+1)(N+3n)^2 N^2/81, ratio of consecutive bounds <= q
    Nn = Nmax + 1
    first = Fr((Nn + 1) * (Nn + 3 * n) ** 2 * Nn ** 2, 81) * b0 ** (Nn - 2 * n) / r ** Nn
    q = (b0 / r) * Fr(Nn + 2, Nn + 1) * Fr(Nn + 1 + 3 * n, Nn + 3 * n) ** 2 * Fr(Nn + 1, Nn) ** 2
    tail = first / (1 - q)
    M_small = Mr * (tot + tail)
    ok3b = reX > 0 and q < 1
    print(f"(C3) r = {r}, beta0 = {b0}: Re(C Delta_n) >= {float(reX):.4f} > 0: {reX > 0}; M_r <= {float(Mr):.5f}; M_small <= {float(M_small):.4g}", flush=True)
    # (C4) boxes beta in [beta0, 1], 0 <= alpha <= beta
    # dyadic cells of width 1/256 (all endpoints and midpoints exact floats): beta in [beta0, 1], alpha in [0, beta_hi]
    NB = int((1 - b0) * 256); worst = 0.0
    for kb in range(NB):
        b_lo = float(b0) + kb / 256.0; b_hi = b_lo + 1 / 256.0
        NA = int(round(b_hi * 256))
        al_lo = np.arange(NA) / 256.0; al_hi = (np.arange(NA) + 1) / 256.0
        bl_, bh_ = np.full(NA, b_lo), np.full(NA, b_hi)
        mid = M.F2hat(IV.point((al_lo + al_hi) / 2), IV.point((bl_ + bh_) / 2))
        one = IV.point(np.ones(NA)); zero = IV.point(np.zeros(NA))
        box = M.F2hat(Dual(IV(al_lo, al_hi), (one, zero)), Dual(IV(bl_, bh_), (zero, one)))
        hw = IV(np.full(NA, -1 / 512.0), np.full(NA, 1 / 512.0))
        enc = mid + box.g[0] * hw + box.g[1] * hw
        worst = max(worst, float(np.max(enc.absmax() / (IV.point(bl_) ** (2 * (n - 3))).lo) * (1 + 1e-12)))
    M_box = Fr(worst).limit_denominator(1000) + Fr(1, 1000)
    print(f"(C4) |F2hat| <= {worst:.5f} beta^{2*(n-3)} for beta in [{b0},1] (dyadic cells 1/256): M_box = {M_box}", flush=True)
    Mtot = max(M_small, M_box)
    Mout = Fr(int(Mtot) + 1)
    ok = ok1 and ok2 and ok3 and ok3b
    json.dump(dict(n=n, M=str(Mout), c_min=str(c_min), M_small=float(M_small), M_box=float(M_box), ok=ok), open(f"consts_n{n}.json", "w"), indent=1)
    print(f"RESULT (n={n}): M = {Mout}, c_min = {c_min}", "=> PART (C) VERIFIED" if ok else "=> FAILED", f"({time.time()-t0:.0f}s)")
