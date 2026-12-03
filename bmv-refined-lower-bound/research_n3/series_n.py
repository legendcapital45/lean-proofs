"""Cancellation-free evaluation of F2hat(alpha,beta) for small beta from its exact power series (part C, step C3):
   F2hat(alpha,beta) = sum_{N >= 2n} beta^{N-6} P_N(r),   r = alpha/beta in [0,1],   P_N(r) = sum_{i+j=N} q_ij r^i,
   q_ij = p_ij c(i,j),  p_ij = [A^i B^j] P(A,B,1)  (exact rationals),  c(i,j) = [(3n-i-j)(3n-i-j-3)/9][j(j-3)/9].
p_ij = h_ij - [i=j=n] - sigma_i sigma_j / C, where h_ij = 1/C (3|i, 3|j, i/3+j/3 <= n), C = binom(n+2,2) and
sigma_k are the (rational) Taylor coefficients of sqrt(sum_{k<=n} (k+1) X^{3k} - C X^{2n}).
Truncation after total degree N1; the remainder is bounded with the Cauchy estimate |p_ij| <= M_r r0^{-(i+j)}:
   |rem| <= E(beta) = M_r sum_{N > N1} r0^{-N} C_N beta^{N-6},         C_N  = sum_{i+j=N} |c(i,j)|
   |d rem/d beta| <= M_r sum r0^{-N} Cb_N beta^{N-7},  Cb_N = sum |c(i,j)| |j-6|
   |d rem/d alpha| <= M_r sum r0^{-N} Ca_N beta^{N-7}, Ca_N = sum |c(i,j)| i        (all for 0 <= alpha <= beta < r0).
Valid for n >= 4 (no negative powers of beta: N - 6 >= 2n - 6 > 0).  The Cauchy radius r0 is admissible when
Re(C Delta_n(1,X^3,X^3)) >= 1 - sum_{k=1..n} (k+1) r0^{3k} - C r0^{2n} > 0 on |X| <= r0 (checked in the constructor),
so that s(X) = sqrt(Delta_n(1,X^3,X^3)) is analytic there and |P(A,B,1)| <= M_r = 2 S/C + 2 r0^{2n} on the torus,
S = sum_{k<=n} (k+1) r0^{3k}.  Two instances are used: a short one (r0 = 1/2, N1 = 2n+26) for beta <= 1/8, and a
long one (r0 = 3/5, N1 = 2n+64) for beta <= 7/20."""
import functools, math, numpy as np
from fractions import Fraction as Fr
from ivec import IV

R0 = Fr(1, 2)


def c_ij(n, i, j):
    k = 3 * n - i - j
    return Fr(k * (k - 3), 9) * Fr(j * (j - 3), 9)


def sqrt_series(g, K):
    """Taylor coefficients (rational) of sqrt(g) to order K, g[0] = 1"""
    s = [Fr(1)]
    for k in range(1, K + 1):
        acc = Fr(g[k]) if k < len(g) else Fr(0)
        for j in range(1, k):
            acc -= s[j] * s[k - j]
        s.append(acc / 2)
    return s


@functools.lru_cache(None)
def coefficients(n, N1):
    C = math.comb(n + 2, 2)
    g = [0] * (3 * n + 1)
    for k in range(n + 1): g[3 * k] += k + 1
    g = g + [0] * max(0, 2 * n + 1 - len(g)); g[2 * n] -= C
    sig = sqrt_series(g, N1)
    def p(i, j):
        h = Fr(1, C) if (i % 3 == 0 and j % 3 == 0 and i // 3 + j // 3 <= n) else Fr(0)
        return h - (1 if (i == n and j == n) else 0) - sig[i] * sig[j] / C
    # sanity: all p_ij of total degree < 2n vanish
    assert all(p(i, N - i) == 0 for N in range(2 * n) for i in range(N + 1))
    PN = {N: [p(i, N - i) * c_ij(n, i, N - i) for i in range(N + 1)] for N in range(2 * n, N1 + 1)}
    return PN


@functools.lru_cache(None)
def admissible(n, r0):
    """True if s(X) = sqrt(Delta_n(1,X^3,X^3)) is analytic on |X| <= r0, i.e. g(X) = sum_{k<=n} (k+1) X^{3k} - C X^{2n}
    has no zero there (the disc is simply connected, so a branch with s(0) > 0 exists; |s|^2 = |g|/C is all the
    Cauchy bound M_r uses).  Either the original sufficient condition 1 - sum_{k>=1} (k+1) r0^{3k} - C r0^{2n} > 0
    (then Re g > 0), or certified isolation of all complex roots of the integer polynomial g (FLINT/Arb
    fmpz_poly.complex_roots) with every |root| > r0."""
    C = math.comb(n + 2, 2)
    r = Fr(r0)
    if 1 - sum((k + 1) * r ** (3 * k) for k in range(1, n + 1)) - C * r ** (2 * n) > 0:
        return True
    import flint
    g = [0] * (3 * n + 1)
    for k in range(n + 1): g[3 * k] += k + 1
    g[2 * n] -= C
    roots = flint.fmpz_poly(g).complex_roots()
    assert sum(m for _, m in roots) == 3 * n
    rr = flint.arb(r.numerator) / r.denominator
    return all(abs(z) > rr for z, _ in roots)        # arb comparison: True only if certainly greater


@functools.lru_cache(None)
def remainder_tables(n, N1, r0=R0, Nmax=400):
    C = math.comb(n + 2, 2)
    r = Fr(r0)
    assert admissible(n, r), "Cauchy radius not admissible"
    S_ = sum((k + 1) * r ** (3 * k) for k in range(n + 1))
    Mr = 2 * Fr(S_, C) + 2 * r ** (2 * n)
    rows = []
    for N in range(N1 + 1, Nmax + 1):
        CN = sum(abs(c_ij(n, i, N - i)) for i in range(N + 1))
        Cb = sum(abs(c_ij(n, i, N - i)) * abs(N - i - 6) for i in range(N + 1))
        Ca = sum(abs(c_ij(n, i, N - i)) * i for i in range(N + 1))
        rows.append((N, float(Mr * CN / r ** N) * (1 + 1e-12), float(Mr * Cb / r ** N) * (1 + 1e-12), float(Mr * Ca / r ** N) * (1 + 1e-12)))
    rows0 = [(j, float(Mr * abs(c_ij(n, 0, j)) / r ** j) * (1 + 1e-12)) for j in range(N1 + 1, Nmax + 1)]
    return Mr, rows, rows0


@functools.lru_cache(None)
def remainder_tables2(n, N1, r0=R0, Nmax=400):
    """second-derivative analogue of remainder_tables (second-order Part B enclosures):
       |d2 rem/d beta2|        <= M_r sum r0^{-N} Cbb_N beta^{N-8},  Cbb_N = sum |c(i,j)| |j-6| |j-7|
       |d2 rem/d alpha d beta| <= M_r sum r0^{-N} Cab_N beta^{N-8},  Cab_N = sum |c(i,j)| i |j-6|
       |d2 rem/d alpha2|       <= M_r sum r0^{-N} Caa_N beta^{N-8},  Caa_N = sum |c(i,j)| i (i-1)
    (termwise differentiation of sum p_ij c(i,j) alpha^i beta^(j-6) with |p_ij| <= M_r r0^-(i+j) and alpha <= beta).
    Beyond Nmax: |c(i,j)| <= N^4/81, the second-derivative factors are <= N^2 and there are N + 1 terms (N >= 3n+3),
    so every tail term is <= M_r (N+1) N^6/81 r0^-N beta^(N-8); consecutive ratios of this majorant are
    <= (beta0/r0)(1 + 1/(N+1))(1 + 1/N)^6 < 1, decreasing in N, so the tail is <= first term / (1 - ratio at Nmax+1)."""
    C = math.comb(n + 2, 2)
    r = Fr(r0)
    assert admissible(n, r), "Cauchy radius not admissible"
    S_ = sum((k + 1) * r ** (3 * k) for k in range(n + 1))
    Mr = 2 * Fr(S_, C) + 2 * r ** (2 * n)
    assert Nmax >= 3 * n + 3
    rows = []
    for N in range(N1 + 1, Nmax + 1):
        cs = [abs(c_ij(n, i, N - i)) for i in range(N + 1)]
        Cbb = sum(c * abs(N - i - 6) * abs(N - i - 7) for i, c in enumerate(cs))
        Cab = sum(c * i * abs(N - i - 6) for i, c in enumerate(cs))
        Caa = sum(c * i * (i - 1) for i, c in enumerate(cs))
        rows.append((N, float(Mr * Cbb / r ** N) * (1 + 1e-12), float(Mr * Cab / r ** N) * (1 + 1e-12), float(Mr * Caa / r ** N) * (1 + 1e-12)))
    N = Nmax + 1
    tail_c = float(Mr * (N + 1) * Fr(N) ** 6 / 81 / r ** N) * (1 + 1e-12)          # times beta^(N-8)
    return rows, tail_c, N


def _powup(x, k):
    """upward-rounded x^k for x >= 0 (repeated multiplication)"""
    out = np.ones_like(x)
    for _ in range(k):
        out = np.nextafter(out * x, np.inf)
    return out


class Series:
    def __init__(self, n, N1=None, beta0=Fr(1, 8), r0=R0):
        assert n >= 4
        self.n = n; self.N1 = N1 if N1 is not None else 2 * n + 26; self.beta0 = float(beta0); self.r0 = Fr(r0)
        PN = coefficients(n, self.N1)
        self.P = {N: [IV.const(q) for q in cs] for N, cs in PN.items()}
        self.P0 = {N: cs[0] for N, cs in self.P.items()}            # alpha = 0
        self.Mr, self.rows, self.rows0 = remainder_tables(n, self.N1, self.r0)
        self.Pf = {N: np.array([float(q) for q in cs]) for N, cs in PN.items()}     # float copies (design only)
        # tail beyond Nmax: consecutive terms have ratio <= q = (beta0/r0)(1+1/Nmax)^5 (and (N+3n)^2 factors), so the
        # tail is <= last * q/(1-q); TAILF bounds 1 + q/(1-q)
        Nmax = self.rows[-1][0]
        q = (Fr(beta0) / self.r0) * Fr(Nmax + 2, Nmax + 1) ** 3 * Fr(Nmax + 2 + 3 * n, Nmax + 1 + 3 * n) ** 2
        assert q < 1
        self.TAILF = float(1 + q / (1 - q)) * 1.001

    def poly(self, r, be):
        """sum_N be^{N-6} P_N(r) (Horner in beta, inner Horner in r); r None means alpha = 0"""
        import rig
        Ns = sorted(self.P)
        if r is None and (isinstance(be, rig.HDual) or (rig.FASTPOLY and isinstance(be, rig.Dual))):
            # alpha = 0, second-order Part B: one polynomial in beta by Horner-with-derivatives (rig.horner)
            return rig.horner([self.P0[N] for N in range(Ns[0], Ns[-1] + 1)], be) * be ** (Ns[0] - 6)
        out = None
        for N in reversed(range(Ns[0], Ns[-1] + 1)):
            if r is None:
                coef = self.P0[N]
            else:
                coef = rig.horner(self.P[N], r)     # IV, Dual and Jet: the original Horner loop (Dual: unless rig.FASTPOLY)
            out = coef if out is None else out * be + coef
        return out * be ** (Ns[0] - 6)

    def poly_float(self, al, be):
        """float64 evaluation (non-rigorous; design tools only)"""
        al = np.asarray(al, float); be = np.asarray(be, float)
        r = np.where(be > 0, al / np.where(be > 0, be, 1.0), 0.0)
        Ns = sorted(self.Pf); out = 0.0
        for N in reversed(range(Ns[0], Ns[-1] + 1)):
            out = out * be + np.polyval(self.Pf[N][::-1], r)
        return out * be ** (Ns[0] - 6)

    def rem(self, bhi):
        """upper bounds (E, E_beta, E_alpha) of the truncation remainder and its partial derivatives for beta <= bhi"""
        bhi = np.asarray(bhi, float)
        assert np.all(bhi <= self.beta0), "series remainder used outside beta <= beta0"
        E = np.zeros_like(bhi); Eb = np.zeros_like(bhi); Ea = np.zeros_like(bhi)
        p = _powup(bhi, self.rows[0][0] - 7)                      # bhi^(N-7) for the first N
        for N, cN, cb, ca in self.rows:
            E += cN * p * bhi; Eb += cb * p; Ea += ca * p
            p = np.nextafter(p * bhi, np.inf)
        N, cN, cb, ca = self.rows[-1]
        pl = _powup(bhi, N - 7); t = self.TAILF
        return (E * 1.000001 + t * cN * pl * bhi, Eb * 1.000001 + t * cb * pl, Ea * 1.000001 + t * ca * pl)

    def rem2(self, bhi):
        """upper bounds (E_bb, E_ab, E_aa) of the second partial derivatives of the truncation remainder for
        0 <= alpha <= beta <= bhi (remainder_tables2)"""
        bhi = np.asarray(bhi, float)
        assert np.all(bhi <= self.beta0), "series remainder used outside beta <= beta0"
        rows, tail_c, Nt = remainder_tables2(self.n, self.N1, self.r0)
        ratio = self.beta0 / float(self.r0) * (1 + 1 / (Nt + 1)) * (1 + 1 / Nt) ** 6 * (1 + 1e-9)   # majorant ratio, N >= Nt
        assert ratio < 1
        Ebb = np.zeros_like(bhi); Eab = np.zeros_like(bhi); Eaa = np.zeros_like(bhi)
        p = _powup(bhi, rows[0][0] - 8)                            # bhi^(N-8) for the first N
        for N, cbb, cab, caa in rows:
            Ebb += cbb * p; Eab += cab * p; Eaa += caa * p
            p = np.nextafter(p * bhi, np.inf)
        tail = tail_c * _powup(bhi, Nt - 8) / (1 - ratio) * 1.000001
        return (Ebb * 1.000001 + tail, Eab * 1.000001 + tail, Eaa * 1.000001 + tail)

    def rem_kappa(self, ulo, K):
        """bounds of |d^k/du^k rem(u)|/k!, k <= K, for u >= ulo (>= 3 ln 4), where rem is the truncation remainder of
        kappa(u) = e^{(n-4)u/2} F2hat(0, e^{-u/3}) = sum_j q_0j e^{lam_j u},  lam_j = (n-4)/2 - (j-6)/3 < 0"""
        ulo = np.asarray(ulo, float)
        out = []
        for k in range(K + 1):
            s = np.zeros_like(ulo)
            for j, cj in self.rows0:
                lam = (self.n - 4) / 2 - (j - 6) / 3
                s += cj * abs(lam) ** k * np.exp(lam * ulo) / math.factorial(k)
            out.append(s * 1.0001 * (1 + self.TAILF))   # covers j > Nmax and the libm exp error (relative < 1e-15)
        return out
