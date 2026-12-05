"""Float experiment (NOT rigorous): smallest eigenvalues of T_1 for large n, with the kernel evaluated in log space.

PHI(w', u) = F2hat(alpha, beta) e^{u/2} c^{n-4} / sqrt(x1^{n-3} x2^{n-3} rho(alpha_1) rho(alpha_2)), x1 = w'+1, x2 = w'+e^u,
c = max(x1, x2), b = min(x1, x2), alpha = (w'/c)^{1/3}, beta = (b/c)^{1/3}, alpha_i = (w'/x_i)^{1/3}  (as in
schur_clean.setup). The scale factor c^{n-4}/(x1 x2)^{(n-3)/2} and alpha, beta are computed from logarithms, so nothing
overflows for any n (the float code of weight_design.matrices overflows for n >~ 25). F2hat uses the clean forms and the
boundary series for beta <= 0.35 (schur_clean.setup).

usage:  VECLIB_MAXIMUM_THREADS=1 ../.venv/bin/python lam_min_large.py n1,n2,... [h] [smin] [smax]
"""
import sys, numpy as np
from scipy.linalg import eigh
import schur_clean as SC


def T_matrix(n, h, smin, smax):
    S = SC.setup(n); F2h, rh = S["F2h"], S["rh"]
    s = np.arange(smin, smax + h / 2, h); N = len(s)
    T = np.empty((N, N))
    for i in range(N):
        u = s[i] - s
        lx1 = np.logaddexp(s[i], 0.0) * np.ones_like(u); lx2 = np.logaddexp(s[i], u)
        lc = np.maximum(lx1, lx2); lb = np.minimum(lx1, lx2)
        al = np.exp((s[i] - lc) / 3); be = np.exp((lb - lc) / 3)
        a1 = np.exp((s[i] - lx1) / 3); a2 = np.exp((s[i] - lx2) / 3)
        with np.errstate(all="ignore"):
            lscale = (n - 4) * lc - (n - 3) / 2 * (lx1 + lx2) + u / 2
            T[i] = F2h(al, be) * np.exp(lscale) / np.sqrt(rh(a1) * rh(a2))
    bad = ~np.isfinite(T)
    T[bad] = 0.0
    return s, (T + T.T) / 2 * h, int(bad.sum())


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1].split(",")]
    h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
    smin = float(sys.argv[3]) if len(sys.argv) > 3 else -40.0
    smax = float(sys.argv[4]) if len(sys.argv) > 4 else 25.0
    for n in ns:
        s, T, bad = T_matrix(n, h, smin, smax)
        ev, V = eigh(T, subset_by_index=[0, 2])
        top = eigh(T, eigvals_only=True, subset_by_index=[len(s) - 1, len(s) - 1])[0]
        print(f"n={n:>2} h={h} s in [{smin:.0f},{smax:.0f}]: smallest {ev[0]:+.3e} {ev[1]:+.3e} {ev[2]:+.3e} "
              f"(peak s = {s[np.argmax(np.abs(V[:, 0]))]:.2f}); largest {top:.4f}; non-finite entries {bad}", flush=True)
