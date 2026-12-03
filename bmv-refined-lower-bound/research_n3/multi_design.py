"""Float design: optimise the multiplier m (d = d0 m) for a comparison operator with K rank-one PSD terms
(the top-K positive eigencomponents of R), then report Perron(|R'|) and lambda_min(R') on a finer grid."""
import os, sys, numpy as np
sys.path.insert(0, os.getcwd())
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize
import weight_design as WD
n = int(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 2
MC = WD.MC
def g(c, x): return sum(ci * np.exp(-0.5 * ((x - sk) / 1.2) ** 2) for ci, sk in zip(c, MC))
h = 0.05; s, PHI, KV, d0 = WD.matrices(n, 0.5, 30.0, h=h, smin=-30.0, smax=20.0); PHI = PHI * h; KV = KV * h
def strip(R, k):
    ev, V = eigsh(R, k=max(k, 1), which="LA")
    for i in range(k):
        if ev[i] > 0: R = R - ev[i] * np.outer(V[:, i], V[:, i])
    return R
def perron(c):
    d = d0 * np.exp(g(c, s)); R = strip(PHI - np.outer(d, d) * KV, K)
    return eigsh(np.abs(R), k=1, which="LA")[0][0]
c0 = np.zeros(len(MC)); p0 = perron(c0)
res = minimize(perron, c0, method="Nelder-Mead", options=dict(maxfev=800, xatol=1e-4, fatol=1e-5))
print(f"n={n}, K={K}: coarse Perron {p0:.4f} -> {res.fun:.4f}; m range [{np.exp(g(res.x, s)).min():.3f}, {np.exp(g(res.x, s)).max():.3f}]", flush=True)
np.save(f"mopt_n{n}_K{K}.npy", res.x)
mfun = lambda x: np.exp(g(res.x, x))
hf = 0.04; s2, R2 = WD.residual_matrix(n, 0.5, 30.0, h=hf, mfun=mfun); R2 = R2 * hf; R2 = (R2 + R2.T) / 2
ev, V = np.linalg.eigh(R2)
print(f"   fine grid: top eigenvalues {np.round(ev[::-1][:3], 4)}, lambda_min {ev[0]:.4f}")
for k in (1, 2, 3):
    Rk = R2.copy()
    for i in range(1, k + 1):
        if ev[-i] > 0: Rk -= ev[-i] * np.outer(V[:, -i], V[:, -i])
    A = np.abs(Rk); print(f"   {k} rank-one term(s): Perron of |R'| = {eigsh((A + A.T) / 2, k=1, which='LA')[0][0]:.4f}", flush=True)
