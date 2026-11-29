"""Is dK/dw a PSD kernel (w = 5a)?  K_w(b,g) = (1/10)[m^2(w+m+3M) + M(M-m)(w+M+2m) - M(M-m)R],  R = sqrt((w+M)(w+M+4m)).
If yes for all w >= 0, then K_w = K_0 + int_0^w dK/dw  is PSD as soon as K_0 is (a 1-D Bochner condition)."""
import numpy as np
def Kt(w, m, M):
    R = np.sqrt((w + M) * (w + M + 4 * m)); return (m * m * (w + m + 3 * M) + M * (M - m) * (w + M + 2 * m) - M * (M - m) * R) / 10
def dKw(w, m, M):
    s = w + M; R = np.sqrt(s * (s + 4 * m)); return (m * m + M * (M - m) * (1 - (s + 2 * m) / R)) / 10
rng = np.random.default_rng(3)
for w in (0.0, 0.5, 5.0, 50.0):
    pts = np.geomspace(1e-3, 1e3, 200)
    K = np.array([[dKw(w, min(x, y), max(x, y)) for y in pts] for x in pts]); dg = np.sqrt(np.diag(K))
    ev = np.linalg.eigvalsh(K / np.outer(dg, dg))[0]
    worst = np.inf
    for t in range(2000):
        p = np.exp(rng.uniform(-7, 7, rng.integers(2, 8)))
        Kp = np.array([[dKw(w, min(x, y), max(x, y)) for y in p] for x in p]); d2 = np.sqrt(np.diag(Kp))
        worst = min(worst, np.linalg.eigvalsh(Kp / np.outer(d2, d2))[0])
    print(f"w={w}: dK/dw on 200-pt grid: min eig {ev:+.3e};  random sets: {worst:+.3e}", flush=True)
