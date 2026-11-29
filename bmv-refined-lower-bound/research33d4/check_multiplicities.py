"""Certificate identity and PSD-ness with repeated eigenvalues (A with <= 3 distinct values, d up to 9)."""
import numpy as np, verify_certificate as V
rng = np.random.default_rng(31)
worst_id = 0; worst_eig = np.inf; worst_E = np.inf
for t in range(200):
    d = rng.integers(4, 10); vals = np.sort(np.exp(rng.normal(0, 1, 3)))
    if t % 4 == 0: vals[0] = 0.0
    a = rng.choice(vals, d)
    X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); B = X @ X.conj().T
    A = np.diag(a).astype(complex)
    lhs = V.words_avg33(A, B) - np.trace(np.linalg.matrix_power(A @ B, 3)).real
    T = V.theta(a); rhs = 3 * sum((B[:, i].conj() @ ((T[i] * B) @ B[:, i])).real for i in range(d))
    worst_id = max(worst_id, abs(lhs - rhs) / max(1, abs(lhs))); worst_E = min(worst_E, lhs / np.linalg.norm(B)**3)
    for i in range(d): worst_eig = min(worst_eig, np.linalg.eigvalsh(T[i])[0] / max(1e-300, np.abs(T[i]).max()))
print(f"repeated eigenvalues: identity rel.err {worst_id:.1e}; min eig Theta {worst_eig:+.1e}; min E/|B|^3 {worst_E:+.2e}")
