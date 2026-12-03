"""PART (A_n), rigorous:  khat(xi) + epshat(xi) >= 0 for all real xi, for the (n,3) convolution kernel
   kappa(u) = e^{(n-4)|u|/2} F2hat(0, e^{-|u|/3}),   eps(u) = ETA e^{-LAM|u|},   epshat(xi) = 2 ETA LAM/(LAM^2+xi^2),
   khat(xi) = 2 int_0^inf kappa(u) cos(xi u) du   (kappa is even).
Consequences (as for n = 3): k = (kappa+eps)/c_n is positive definite, and T_0 = kappa*/c_n >= -2 ETA/(LAM c_n) > -1.
Steps (f = khat + epshat):
 (A1) M2 >= sup|f''|:  2 int u^2 |kappa| (interval upper sums, tail |kappa(u)| <= M e^{-n u/6}) + 12 ETA/LAM^3.
 (A2) grid xi_j = j*HX on [0, XI]:  f(xi_j) and f'(xi_j) from Arb integrals on [0,UA] (acb.integral; the integrand is
      analytic near the real axis: Q1(1,beta) has positive coefficients and sqrt(analytic=True) guards the branch cut)
      plus tails; check f(xi_j) - |f'(xi_j)| HX - M2 HX^2/2 > 0, which covers [xi_j, xi_j + HX].
 (A3) xi >= XI:  khat(xi) = -2 kappa'(0)/xi^2 + (2/xi^3) int kappa''' sin  >=  (2/xi^3)(-kappa'(0) xi - I3),
      I3 = int_0^inf |kappa'''| (interval Taylor arithmetic on cells, second-order Taylor form around each cell
      midpoint; tail from the power series of part C).  Hence xi^3 f(xi) >= phi(xi) - 2 I3, phi(xi) = -2 kappa'(0) xi + 2 ETA LAM xi^3/(LAM^2+xi^2), which is
      increasing when kappa'(0) <= 0; so f > 0 on [XI, inf) once phi(XI) > 2 I3.
 (A3') with --tail4, one more integration by parts (kappa is smooth on [0, inf), all its derivatives decay
      exponentially):  khat(xi) = -2 kappa'(0)/xi^2 + 2 kappa'''(0)/xi^4 + (2/xi^4) int kappa'''' cos, hence
      xi^4 f(xi) >= psi(xi) + 2 kappa'''(0) - 2 I4,   psi(xi) = -2 kappa'(0) xi^2 + 2 ETA LAM xi^4/(LAM^2+xi^2) (increasing),
      I4 = int_0^inf |kappa''''| (cells as for I3; tail from the same power series with |lambda_j|^3 for lambda_j^2).
      So f > 0 on [XI4, inf) once psi(XI4) > 2 I4 - 2 kappa'''(0); the grid (A2) then runs to min(XI, XI4).
 --cellref=R: the cells for (A1), (A3), (A3') have width 1/(256 R) on [0, 3.25) (clean forms), 1/256 beyond.
usage: python partA_n.py n [--ua=UA] [--cellref=R] [--tail4] [--tailonly]      (--tailonly: stop after the tail bounds)"""
import sys, time, json, math, numpy as np, flint
from fractions import Fraction as Fr
from flint import arb, acb, acb_poly
import sympy as sp
import rig
from ivec import IV
from dualiv import Dual
from jetiv import Jet, exp_jet

UA, HX = 60, Fr(1, 50)


def to_arb(c):
    c = sp.nsimplify(c)
    if c.is_Rational: return arb(int(c.p)) / int(c.q)
    f = sp.lambdify((), c, **__import__("tables_n").LAMB); return f()


class KappaArb:
    """kappa(z) for complex z (Arb), from the clean forms"""
    def __init__(self, n):
        self.n = n; M = rig.rmodel(n)
        def polys(cl):
            out = {}
            for key in ("n0", "n1", "d", "q"):
                cs = cl.c[key]
                out[key] = None if cs is None else acb_poly([acb(to_arb(x)) for x in cs])
            return out, cl.j
        self.V = [polys(v) for v in M.V]
        self.U0 = []
        for u in M.U:
            P, j = polys(u); S = P["q"](acb(0)).sqrt()
            num = (P["n0"](acb(0)) if P["n0"] is not None else acb(0)) + (P["n1"](acb(0)) * S if P["n1"] is not None else acb(0))
            self.U0.append(num / (P["d"](acb(0)) * S ** j))
        mx = max(j for i, j, co in rig.CE.model(n)["Ph"] if i == 0)
        coeffs = [acb(0)] * (3 * mx + 1)
        for i, j, co in rig.CE.model(n)["Ph"]:
            if i == 0: coeffs[3 * j] = acb(to_arb(co))
        self.Pol0 = acb_poly(coeffs)

    def __call__(self, z, analytic=False):
        be = (-z / 3).exp()
        F = self.Pol0(be)
        for k, w in ((0, 1), (1, 2), (2, 1)):
            P, j = self.V[k]
            S = P["q"](be).sqrt(analytic=analytic)
            num = (P["n0"](be) if P["n0"] is not None else acb(0)) + (P["n1"](be) * S if P["n1"] is not None else acb(0))
            F = F - w * self.U0[k] * num / (P["d"](be) * S ** j)
        if self.n != 4:
            F = F * ((self.n - 4) * z / 2).exp()
        return F


SER_U = 6.25          # for u >= SER_U (beta = e^{-u/3} <= 1/8) and n >= 5: short exact power series
SER_U2 = 3.25         # for SER_U2 <= u < SER_U (beta < 0.338 <= 7/20): long power series


def _kappa_cells(M, n, U0, U1, K, use_series):
    """use_series: False (clean forms), "small" or "big" (which exact power series)"""
    E0, E1 = rig.exp_iv(U0, Fr(-1, 3)), rig.exp_iv(U1, Fr(-1, 3))
    Eb = IV(np.minimum(E0.lo, E1.lo), np.maximum(E0.hi, E1.hi))
    be = exp_jet(Eb, Fr(-1, 3), K)
    F = rig.series(n, use_series).poly(None, be) if use_series else M.F2hat(None, be, alpha_zero=True)
    if n != 4:
        P0, P1 = rig.exp_iv(U0, Fr(n - 4, 2)), rig.exp_iv(U1, Fr(n - 4, 2))
        F = F * exp_jet(IV(np.minimum(P0.lo, P1.lo), np.maximum(P0.hi, P1.hi)), Fr(n - 4, 2), K)
    c = F.c
    if use_series:                                  # truncation remainder of the series (bounds on |rem^(k)|/k!)
        b = rig.series(n, use_series).rem_kappa(np.minimum(U0, U1), K)
        c = [ck + IV(-bk, bk) for ck, bk in zip(c, b)]
    return c


def kappa_iv(M, n, U0, U1, K=0):
    """enclosures of kappa^{(k)}/k! (k <= K) on the cells [U0,U1] (Jet arithmetic; exponentials from Arb).
    For n >= 5, cells with u >= SER_U2 use the cancellation-free power series (cells must be sorted by u)."""
    U0 = np.asarray(U0, float); U1 = np.asarray(U1, float)
    if n < 5:
        return _kappa_cells(M, n, U0, U1, K, False)
    groups = [(U0 < SER_U2, False), ((U0 >= SER_U2) & (U0 < SER_U), "big"), (U0 >= SER_U, "small")]
    out = None
    for mask, which in groups:
        idx = np.nonzero(mask)[0]
        if len(idx) == 0: continue
        c = _kappa_cells(M, n, U0[idx], U1[idx], K, which)
        if out is None:
            out = [[np.full(len(U0), np.nan), np.full(len(U0), np.nan)] for _ in c]
        for o, ck in zip(out, c):
            o[0][idx] = np.broadcast_to(ck.lo, (len(idx),)); o[1][idx] = np.broadcast_to(ck.hi, (len(idx),))
    assert not any(np.isnan(o[0]).any() or np.isnan(o[1]).any() for o in out)
    return [IV(o[0], o[1]) for o in out]


if __name__ == "__main__":
    n = int(sys.argv[1]); t0 = time.time()
    if len(sys.argv) > 2 and not sys.argv[2].startswith("--"): HX = Fr(sys.argv[2])
    if n >= 6: UA = min(60, 72 // (n - 4))        # Arb integration range: the factor e^{(n-4)u/2} costs precision
    for a_ in sys.argv[2:]:
        if a_.startswith("--ua="): UA = int(a_[5:])   # override, e.g. when M e^{-n UA/6} would be too large
    TAIL4 = "--tail4" in sys.argv[2:]; TAILONLY = "--tailonly" in sys.argv[2:]
    CR = 1                 # --cellref=R: cells of width 1/(256 R) on [0, SER_U2), where kappa comes from the clean forms
    for a_ in sys.argv[2:]:
        if a_.startswith("--cellref="): CR = int(a_[10:])
    assert CR >= 1 and CR & (CR - 1) == 0 and (CR == 1 or n >= 5)
    cfg = json.load(open(f"weight_n{n}.json")); consts = json.load(open(f"consts_n{n}.json"))
    ETA, LAM = Fr(cfg["eta"]).limit_denominator(1000), Fr(cfg["lam"]).limit_denominator(1000)
    PREC = 90 + int((n - 4) * UA / 2 / 0.693)
    flint.ctx.prec = PREC
    eta, lam = arb(ETA.numerator) / ETA.denominator, arb(LAM.numerator) / LAM.denominator
    Mb = arb(Fr(consts["M"]).numerator) / Fr(consts["M"]).denominator
    M = rig.rmodel(n)
    print(f"PART (A_{n}): ETA = {ETA}, LAM = {LAM}, M = {consts['M']}, Arb precision {PREC} bits, UA = {UA}", flush=True)
    # kappa'(0+) (thin Jet at u = 0)
    c0 = kappa_iv(M, n, np.array([0.0]), np.array([0.0]), K=1)
    kp0 = c0[1]
    print(f"(A0) kappa(0) in [{c0[0].lo[0]:.10f}, {c0[0].hi[0]:.10f}], kappa'(0+) in [{kp0.lo[0]:.10f}, {kp0.hi[0]:.10f}]", flush=True)
    # (A1) M2 and the integrals of u^k |kappa| on [0, UA] by upper sums on cells of width 1/256
    # cells only on [0, UC]: beyond UC the factor e^{(n-4)u/2} amplifies float64 rounding, and the analytic tail
    # bound |kappa(u)| <= M e^{-n u/6} (part C) is used instead
    UC = 60 if n >= 5 else UA                     # n >= 5: the series removes the e^{(n-4)u/2} amplification
    if CR == 1:
        NCELL = UC * 256
        U0 = np.arange(NCELL) / 256.0; U1 = (np.arange(NCELL) + 1) / 256.0
    else:
        # --cellref (2026-12-03): on [0, SER_U2) the cell enclosures of the higher Taylor coefficients of the clean forms
        # are very loose at width 1/256 (n = 14: int|kappa'''| <= 31974 against a midpoint sum of 952), and the h^2 term
        # of the Taylor form below inherits that; cells of width 1/(256 CR) there, 1/256 beyond (exact dyadic nodes)
        NA = int(SER_U2 * 256 * CR); NB = int((UC - SER_U2) * 256)
        U0 = np.concatenate([np.arange(NA) / (256.0 * CR), SER_U2 + np.arange(NB) / 256.0])
        U1 = np.concatenate([(np.arange(NA) + 1) / (256.0 * CR), SER_U2 + (np.arange(NB) + 1) / 256.0])
    WC = U1 - U0                                   # cell widths (powers of 2: the weighted sums below are exact scalings)
    cK = kappa_iv(M, n, U0, U1, K=6 if TAIL4 else 5)
    cM = kappa_iv(M, n, (U0 + U1) / 2, (U0 + U1) / 2, K=5 if TAIL4 else 4)
    # Second-order Taylor form on each cell (half-width h = 1/512, midpoint m), with c_k = kappa^(k)/k!:
    #   |c_k(u)| <= |c_k(m)| + (k+1)|c_{k+1}(m)| h + C(k+2,2) max_cell|c_{k+2}| h^2,
    # intersected with the direct cell enclosure. The crude cell enclosure only enters with h^2; the first-order
    # (mean-value) form used before 2026-12-02 overestimated int|kappa'''| about 9x (n = 9, 10).
    def taylor2_absmax(k):
        h = WC / 2                                 # cell half-widths (1/512 without --cellref)
        b = cM[k].absmax() + (k + 1) * cM[k + 1].absmax() * h + math.comb(k + 2, 2) * cK[k + 2].absmax() * h * h
        return np.minimum(b, cK[k].absmax())
    ak = taylor2_absmax(0)
    def tail_moment(k, Ut):    # int_Ut^inf u^k M e^{-n u/6} du = M e^{-n Ut/6} sum_{i<=k} k!/(k-i)! Ut^{k-i} (6/n)^{i+1}
        s = arb(0)
        for i in range(k + 1):
            s += arb(math.factorial(k) // math.factorial(k - i)) * arb(Ut) ** (k - i) * (arb(6) / n) ** (i + 1)
        return Mb * (-(arb(n) * Ut) / 6).exp() * s
    mom = []
    for k in range(3):
        s = float(np.sum((U1 ** k) * ak * WC)) * (1 + 1e-9)
        mom.append(arb(s) + tail_moment(k, UC))
    M2 = 2 * mom[2] + 12 * eta / lam ** 3
    print(f"(A1) int|kappa| <= {mom[0].upper()}, int u|kappa| <= {mom[1].upper()}, int u^2|kappa| <= {mom[2].upper()};  M2 = {M2.upper()}"
          + (f"   [cells of width 1/{256 * CR} on [0,{SER_U2}), 1/256 on [{SER_U2},{UC}]: {len(U0)} cells]" if CR > 1 else ""), flush=True)
    # (A3) I3 = int |kappa'''|: cells + power-series tail
    # second-order Taylor form of c3 = kappa'''/6 on each cell (see taylor2_absmax)
    I3_cells = float(np.sum(6 * taylor2_absmax(3) * WC)) * (1 + 1e-9)
    r = Fr(1, 2); Cb = math.comb(n + 2, 2)
    S_ = sum((k + 1) * r ** (3 * k) for k in range(n + 1))
    Mr = arb(Fr(S_, Cb).numerator) / Fr(S_, Cb).denominator * 2 + 2 * (arb(1) / 2) ** (2 * n)
    def cij(i, j):
        kk = 3 * n - i - j; return Fr(kk * (kk - 3), 9) * Fr(j * (j - 3), 9)
    tail3 = arb(0)
    for j in range(2 * n, 400):
        lamj = arb(n - 4) / 2 - arb(j - 6) / 3
        cj = cij(0, j)
        tail3 += Mr * arb(2) ** j * (arb(abs(cj.numerator)) / cj.denominator) * lamj ** 2 * (lamj * UC).exp()
    tail3 = tail3 * 2      # generous cover of j >= 400 (terms decay geometrically, ratio <= 2 e^{-UC/3})
    I3 = arb(I3_cells) + tail3
    kp0a = arb(float(kp0.hi[0]))         # upper bound of kappa'(0), negative
    if not kp0.hi[0] < 0:
        print("(A3) kappa'(0) is not negative: this route does not apply"); sys.exit(1)
    # xi^3 f(xi) >= phi(xi) - 2 I3,  phi(xi) = -2 kappa'(0) xi + 2 ETA LAM xi^3/(LAM^2 + xi^2)  (increasing)
    phi = lambda x: -2 * kp0a * x + 2 * eta * lam * x ** 3 / (lam ** 2 + x ** 2)
    XIq = Fr(1, 2)
    while not (phi(arb(XIq.numerator) / XIq.denominator) - 2 * I3 > 0): XIq += Fr(1, 2)
    XIf = float(XIq)
    print(f"(A3) I3 = int|kappa'''| <= {I3.upper()} (cells {I3_cells:.5f}, tail {tail3.upper()}); kappa'(0) <= {kp0.hi[0]:.6f};"
          f"  phi(XI) > 2 I3 at XI = {XIq}  =>  f(xi) > 0 for xi >= {XIq}", flush=True)
    extra = {}
    if TAIL4:   # (A3') I4 = int |kappa''''|: cells (second-order Taylor form of c4 = kappa''''/24) + power-series tail
        I4_cells = float(np.sum(24 * taylor2_absmax(4) * WC)) * (1 + 1e-9)
        tail4 = arb(0)
        for j in range(2 * n, 400):
            lamj = arb(n - 4) / 2 - arb(j - 6) / 3
            cj = cij(0, j)
            tail4 += Mr * arb(2) ** j * (arb(abs(cj.numerator)) / cj.denominator) * abs(lamj) ** 3 * (lamj * UC).exp()
        tail4 = tail4 * 2      # j >= 400, as for tail3
        I4 = arb(I4_cells) + tail4
        c3 = kappa_iv(M, n, np.array([0.0]), np.array([0.0]), K=3)[3]          # kappa'''(0+)/6 (thin Jet at u = 0)
        k3lo = 6 * arb(float(c3.lo[0]))                                         # lower bound of kappa'''(0+)
        psi = lambda x: -2 * kp0a * x ** 2 + 2 * eta * lam * x ** 4 / (lam ** 2 + x ** 2)
        XI4 = Fr(1, 2)
        while not (psi(arb(XI4.numerator) / XI4.denominator) + 2 * k3lo - 2 * I4 > 0): XI4 += Fr(1, 2)
        print(f"(A3') I4 = int|kappa''''| <= {I4.upper()} (cells {I4_cells:.5f}, tail {tail4.upper()}); kappa'''(0+) >= "
              f"{float(k3lo.lower()):.6f};  psi(XI4) > 2 I4 - 2 kappa'''(0) at XI4 = {XI4}  =>  f(xi) > 0 for xi >= {XI4}",
              flush=True)
        extra = dict(I4_upper=float(I4.upper()), kappa_ppp0_lower=float(k3lo.lower()), XI3=str(XIq), XI4=str(XI4))
        XIq = min(XIq, XI4); XIf = float(XIq)
    if TAILONLY:
        sys.exit(0)
    # (A2) grid
    K = KappaArb(n)
    tail0 = 2 * Mb * (arb(6) / n) * (-(arb(n) * UA) / 6).exp()
    tail1 = 2 * tail_moment(1, UA)
    flint.ctx.prec = PREC                          # (re)set the working precision for the Arb integrals
    # adaptive steps: from xi_j go to xi_j + h_j with |f'(xi_j)| h_j + M2 h_j^2/2 <= f(xi_j)/2 (h_j <= HX, dyadic),
    # so that f >= f(xi_j)/2 > 0 on [xi_j, xi_j + h_j]
    HXf = float(HX); xiq = Fr(0); npts = 0
    worst = None; t1 = time.time(); lastprint = -1
    while True:
        xi = arb(xiq.numerator) / xiq.denominator
        E1 = acb.integral(lambda z, a: K(z, a) * (acb(0, 1) * xi * z).exp(), 0, UA, rel_tol=arb(2) ** -40, abs_tol=arb(2) ** -50)
        E2 = acb.integral(lambda z, a: z * K(z, a) * (acb(0, 1) * xi * z).exp(), 0, UA, rel_tol=arb(2) ** -40, abs_tol=arb(2) ** -50)
        f = 2 * E1.real + arb(0, 1) * tail0 + 2 * eta * lam / (lam ** 2 + xi ** 2)
        fp = -2 * E2.imag + arb(0, 1) * tail1 - 4 * eta * lam * xi / (lam ** 2 + xi ** 2) ** 2
        npts += 1
        if not f > 0:
            print(f"(A2) FAIL at xi = {xi}: f = {f}, f' = {fp}"); sys.exit(1)
        fl, fpu, m2u = float(f.lower()), float(abs(fp).upper()), float(M2.upper())
        hh = (-fpu + math.sqrt(fpu * fpu + m2u * fl)) / m2u                # root of fpu h + m2 h^2/2 = fl/2
        hq = Fr(1, 1 << 20)
        while hq * 2 <= min(hh, HXf): hq *= 2                              # dyadic step <= min(hh, HX)
        if hq == Fr(1, 1 << 20) and hh < float(hq):
            print(f"(A2) FAIL (step too small) at xi = {xi}: f = {f}, f' = {fp}"); sys.exit(1)
        hA = arb(hq.numerator) / hq.denominator
        low = f - abs(fp) * hA - M2 * hA * hA / 2
        assert low > 0
        if worst is None or low.lower() < worst[0]: worst = (float(low.lower()), float(xi.mid()), float(f.mid()))
        if int(float(xiq)) > lastprint:
            lastprint = int(float(xiq)); print(f"   xi = {float(xiq):.2f}: f = {f.mid()}, f' = {fp.mid()}, step {float(hq):.4g}  ({time.time()-t1:.0f}s)", flush=True)
        xiq += hq
        if xiq >= XIq: break
    print(f"(A2) {npts} adaptive grid points on [0,{float(xiq):.2f}] (steps <= {HX}): min over the steps of f - |f'|h - M2 h^2/2 = {worst[0]:.3e} at xi ~ {worst[1]:.2f} (f = {worst[2]:.4f})", flush=True)
    E0 = acb.integral(lambda z, a: K(z, a), 0, UA, rel_tol=arb(2) ** -40, abs_tol=arb(2) ** -50)
    khat0 = 2 * E0.real + arb(0, 1) * tail0
    json.dump(dict(n=n, khat0_upper=float(khat0.upper()), kappa_p0_upper=float(kp0.hi[0]), I3_upper=float(I3.upper()), M2=float(M2.upper()), **extra),
              open(f"partA_n{n}.json", "w"), indent=1)
    print(f"RESULT (n={n}): khat + epshat >= 0 on [0,inf)  =>  PART (A) VERIFIED  (khat(0) in [{khat0.lower()}, {khat0.upper()}]; "
          f"T_0 >= -2 ETA/(LAM c_n) = {-2*float(ETA)/(float(LAM)*float(M.cn.lo[0])):.4f})  ({time.time()-t0:.0f}s)")
