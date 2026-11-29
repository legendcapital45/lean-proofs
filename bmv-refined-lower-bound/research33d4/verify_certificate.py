"""End-to-end check of the explicit Schur certificate for E_{3,3} in dimension d (variant N1):
  Theta^(i)_{jk} = P_{a_i}(a_j,a_k)  if a_j,a_k > a_i;   N_{a_i}(a_j,a_k)  if a_j,a_k < a_i;   0 otherwise,
  N_c(a,b) = (c-a)(c-b) sqrt((c+4a)(c+4b))/10,   P_a(b,c) = Delta(a,b,c) - N_{max(b,c)}(a, min(b,c)).
Claim: A_{3,3}(A,B) - Tr(AB)^3 = 3 sum_i b_i^* (Theta^(i) o B) b_i, and every Theta^(i) is PSD.
(1) identity on random complex PSD A,B for d = 4..8; (2) min eigenvalue of all Theta^(i); (3) big grids."""
import itertools, numpy as np
rng = np.random.default_rng(8)
def D(x, y, z): return (x**3 + y**3 + z**3 + x*x*y + x*x*z + y*y*x + y*y*z + z*z*x + z*z*y - 9*x*y*z) / 10
def N(c, a, b): return (c - a) * (c - b) * np.sqrt((c + 4*a) * (c + 4*b)) / 10
def P(a, b, c):
    lo, hi = min(b, c), max(b, c); return D(a, lo, hi) - N(hi, a, lo)
def theta(a):
    d = len(a); T = np.zeros((d, d, d))
    for i in range(d):
        for j in range(d):
            for k in range(d):
                if j == i or k == i: continue
                if a[j] > a[i] and a[k] > a[i]: T[i, j, k] = P(a[i], a[j], a[k])
                elif a[j] < a[i] and a[k] < a[i]: T[i, j, k] = N(a[i], a[j], a[k])
    return T
def words_avg33(A, B):
    tot = 0
    for pos in itertools.combinations(range(6), 3):
        M = np.eye(A.shape[0], dtype=complex)
        for t in range(6): M = M @ (A if t in pos else B)
        tot += np.trace(M)
    return (tot / 20).real
worst_id = 0; worst_eig = np.inf
for trial in range(300):
    d = rng.integers(4, 9)
    a = np.exp(rng.normal(0, 1.5, d)) if trial % 2 else rng.uniform(0, 1, d)
    X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); B = X @ X.conj().T
    A = np.diag(a).astype(complex)
    lhs = words_avg33(A, B) - np.trace(np.linalg.matrix_power(A @ B, 3)).real
    T = theta(a)
    rhs = 3 * sum((B[:, i].conj() @ ((T[i] * B) @ B[:, i])).real for i in range(d))
    worst_id = max(worst_id, abs(lhs - rhs) / max(1, abs(lhs)))
    for i in range(d):
        ev = np.linalg.eigvalsh(T[i])[0]; scale = max(1e-300, np.max(np.abs(T[i])))
        worst_eig = min(worst_eig, ev / scale)
print(f"identity A33 - Tr(AB)^3 == certificate: max relative error {worst_id:.2e} over 300 random (A,B), d = 4..8")
print(f"min eigenvalue of the Theta^(i) (relative): {worst_eig:+.3e}")
# large grids for the forced kernel P_1 on (1, inf) and P_0 on (0, inf)
for a0, pts in [(1.0, 1 + np.geomspace(1e-4, 1e3, 300)), (0.0, np.geomspace(1e-4, 1e4, 300)), (1.0, np.linspace(1.001, 3, 300))]:
    K = np.array([[P(a0, u, v) for v in pts] for u in pts]); dg = np.sqrt(np.diag(K))
    print(f"P_{a0:.0f} on {len(pts)} points [{pts[0]:.4g}, {pts[-1]:.4g}]: min eigenvalue of normalised kernel {np.linalg.eigvalsh(K / np.outer(dg, dg))[0]:+.3e}")
