"""Same explicit construction for general n (m = 3): sigma_c(a) = sqrt(Delta_n(c,a,a)) (a < c),
P_a(b,c) = Delta_n(a,b,c) - sigma_c(a) sigma_c(b)  (a < b <= c).  Test PSD of P_1 on (1,inf), P_0 on (0,inf),
and the end-to-end identity + PSD of all Theta^(i) for random d x d complex B."""
import itertools, numpy as np
from math import comb
rng = np.random.default_rng(21)
def h(n, a, b, c):
    s = 0.0
    for i in range(n + 1):
        for j in range(n + 1 - i): s += a**i * b**j * c**(n - i - j)
    return s
def D(n, a, b, c): return h(n, a, b, c) / comb(n + 2, 2) - (a * b * c) ** (n / 3)
def sig(n, c, a): return np.sqrt(max(D(n, c, a, a), 0.0))
def P(n, a, b, c):
    lo, hi = min(b, c), max(b, c); return D(n, a, lo, hi) - sig(n, hi, a) * sig(n, hi, lo)
def theta(n, a):
    d = len(a); T = np.zeros((d, d, d))
    for i in range(d):
        for j in range(d):
            for k in range(d):
                if j == i or k == i: continue
                if a[j] > a[i] and a[k] > a[i]: T[i, j, k] = P(n, a[i], a[j], a[k])
                elif a[j] < a[i] and a[k] < a[i]: T[i, j, k] = sig(n, a[i], a[j]) * sig(n, a[i], a[k])
    return T
def avg_words(A, B, n, m):
    tot = 0; cnt = 0
    for pos in itertools.combinations(range(n + m), n):
        M = np.eye(A.shape[0], dtype=complex)
        for t in range(n + m): M = M @ (A if t in pos else B)
        tot += np.trace(M); cnt += 1
    return (tot / cnt).real
for n in (1, 2, 4, 5, 6, 9):
    worst_id = 0; worst_eig = np.inf
    for trial in range(60):
        d = rng.integers(4, 7); a = np.exp(rng.normal(0, 1.2, d))
        X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); B = X @ X.conj().T
        An = np.diag(a ** (n / 3)).astype(complex)
        lhs = avg_words(np.diag(a).astype(complex), B, n, 3) - np.trace(np.linalg.matrix_power(An @ B, 3)).real
        T = theta(n, a)
        rhs = 3 * sum((B[:, i].conj() @ ((T[i] * B) @ B[:, i])).real for i in range(d))
        worst_id = max(worst_id, abs(lhs - rhs) / max(1, abs(lhs)))
        for i in range(d): worst_eig = min(worst_eig, np.linalg.eigvalsh(T[i])[0] / max(1e-300, np.abs(T[i]).max()))
    mins = []
    for a0, pts in [(1.0, 1 + np.geomspace(1e-3, 1e2, 200)), (0.0, np.geomspace(1e-3, 1e3, 200))]:
        K = np.array([[P(n, a0, u, v) for v in pts] for u in pts]); dg = np.sqrt(np.diag(K))
        mins.append(np.linalg.eigvalsh(K / np.outer(dg, dg))[0])
    print(f"n={n}: identity rel.err {worst_id:.1e}; min eig of Theta^(i) {worst_eig:+.1e}; grid kernels P_1, P_0 min eig {mins[0]:+.2e}, {mins[1]:+.2e}", flush=True)
