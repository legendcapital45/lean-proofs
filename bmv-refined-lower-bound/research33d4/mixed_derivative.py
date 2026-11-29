"""K(beta,gamma) = P_a(a+beta, a+gamma) (n=3) vanishes at beta=0, so K(s,t) = <1_[0,s], M 1_[0,t]> with
M = d^2K/dbeta dgamma = rho(x) delta(x-y) + m(x,y).  K PSD <=> M PSD.  Here:
  rho(x) = d_m Kt(x,x) - d_M Kt(x,x)   (Kt(m,M) = K for m <= M),   m(x,y) = d_m d_M Kt(min, max).
Check (1) the closed form 10K = b^2[w+b+3g+4g(g-b)/(w+g+2b+R)], (2) rho >= 0, (3) is the smooth part m PSD?"""
import numpy as np
def D(x, y, z): return (x**3 + y**3 + z**3 + x*x*y + x*x*z + y*y*x + y*y*z + z*z*x + z*z*y - 9*x*y*z) / 10
def Kt(a, m, M):   # m <= M, offsets from a
    w = 5 * a; R = np.sqrt((w + M) * (w + M + 4 * m))
    return m * m * (w + m + 3 * M + 4 * M * (M - m) / (w + M + 2 * m + R)) / 10
def Kdirect(a, m, M):
    b, c = a + m, a + M
    return D(a, b, c) - (c - a) * (c - b) * np.sqrt((c + 4 * a) * (c + 4 * b)) / 10
a = 1.0
print("closed form check:", max(abs(Kt(a, m, M) - Kdirect(a, m, M)) for m, M in [(0.1, 0.5), (1, 3), (0.01, 7), (2, 2.5)]))
h = 1e-5
def dm(m, M): return (Kt(a, m + h, M) - Kt(a, m - h, M)) / (2 * h)
def dM(m, M): return (Kt(a, m, M + h) - Kt(a, m, M - h)) / (2 * h)
def dmdM(m, M): return (Kt(a, m + h, M + h) - Kt(a, m + h, M - h) - Kt(a, m - h, M + h) + Kt(a, m - h, M - h)) / (4 * h * h)
xs = np.geomspace(1e-3, 1e2, 12)
print("rho(x) = d_m Kt - d_M Kt on the diagonal:", [f"{dm(x, x) - dM(x, x):.3g}" for x in xs[::2]])
for a in (1.0, 0.0):
    pts = np.geomspace(1e-3, 1e2, 160)
    Mm = np.array([[dmdM(min(x, y), max(x, y)) if x != y else dmdM(x, x * (1 + 1e-9)) for y in pts] for x in pts])
    # weight by sqrt of grid spacing (quadrature) so eigenvalues approximate the operator's
    wts = np.sqrt(np.gradient(pts)); Mw = Mm * np.outer(wts, wts)
    ev = np.linalg.eigvalsh(Mw)
    print(f"a={a}: smooth part m(x,y) on 160 pts: min eig {ev[0]:+.3e}, max eig {ev[-1]:+.3e}  (sign pattern of m: min {Mm.min():+.3g}, max {Mm.max():+.3g})")
