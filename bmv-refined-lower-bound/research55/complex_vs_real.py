"""Is the worst case of E_{5,5} over PSD B ever complex?  For fixed eigenvalues a, minimise
pos/(|cos phi|*neg) (E < 0 iff this is < 1, only when cos phi < 0) over B = G G^* with G complex vs real."""
import numpy as np, sys
from scipy.optimize import minimize
from walks import pos_neg
from wordavg_check import check_identity
n = m = 5
def ratio(B, a):
    P, N, c = pos_neg(n, m, a, B)
    return P / (-c * N) if (c < 0 and N > 0) else 9.0
def worst(a, cplx, trials=120, seed=0):
    rng = np.random.default_rng(seed); best = (9.0, None)
    def obj(p):
        G = (p[:9] + (1j * p[9:] if cplx else 0)).reshape(3, 3); B = G @ G.conj().T
        return ratio(B / np.trace(B).real, a)
    k = 18 if cplx else 9
    for t in range(trials):
        r = minimize(obj, rng.normal(size=k), method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-11, "fatol": 1e-13})
        if r.fun < best[0]: best = (r.fun, r.x)
    return best
if __name__ == "__main__":
    check_identity()
    for a in [(1.0, 0.5, 0.25), (1.0, 0.3, 0.1), (1.0, 0.9, 0.2), (1.0, 0.5, 0.495), (1.0, 0.0906, 0.0905), (1.0, 0.0027, 0.0005)]:
        r_real = worst(a, False); r_cplx = worst(a, True)
        G = (r_cplx[1][:9] + 1j * r_cplx[1][9:]).reshape(3, 3); B = G @ G.conj().T
        _, _, c = pos_neg(n, m, a, B)
        print(f"a={a}: min ratio real {r_real[0]:.6f} | complex {r_cplx[0]:.6f} (cos phi at complex optimum {c:+.4f})", flush=True)
