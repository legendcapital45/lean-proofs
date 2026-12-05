"""Float probe (NOT rigorous): is kappa_n convex on (0, inf)?  By Polya's criterion an even, continuous function that is
convex on (0, inf) and tends to 0 is positive definite, so convexity of kappa_n would give kappa_hat_n >= 0, i.e. the
boundary operator T_0 (convolution by kappa_n / c_n) is positive semidefinite.

usage:  ../.venv/bin/python polya_kappa.py n1,n2,...
"""
import sys, numpy as np
import schur_clean as SC

for n in [int(x) for x in sys.argv[1].split(",")]:
    S = SC.setup(n); k = S["kappa"]
    u = np.linspace(1e-4, 30.0, 300001); h = u[1] - u[0]
    K = k(u); d1 = np.gradient(K, h); d2 = (K[2:] - 2 * K[1:-1] + K[:-2]) / h ** 2
    neg = d2 < -1e-9 * np.abs(d2).max()
    where = f"u in [{u[1:-1][neg].min():.3f}, {u[1:-1][neg].max():.3f}]" if neg.any() else "none"
    print(f"n={n:>2}: kappa(0+) = {K[0]:.5g}, kappa'(0+) = {d1[0]:+.5g}, max kappa' on (0,30) = {d1.max():+.3g}, "
          f"min kappa'' = {d2.min():+.4g} (relative {d2.min() / np.abs(d2).max():+.2e}); kappa'' < 0 at {where}", flush=True)
