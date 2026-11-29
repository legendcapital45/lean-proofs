"""Word-wise form: with C = A^{1/2} B A^{1/2} = U diag(c) U*, G = U* A U (PD),
   Re Tr(A^2B^2AB) - Tr(AB)^3 = -(1/2) sum_{ij} (c_i-c_j)^2 (c_i+c_j) Re Q_ij,   Q = G o (G^{-1})^T.
(1) verify the identity numerically; (2) maximise S(G,c) = sum_{i!=j}(c_i-c_j)^2(c_i+c_j) Re Q_ij (should be <= 0)."""
import numpy as np
from scipy.optimize import minimize
rng = np.random.default_rng(3)
def sqrtm_psd(M):
    w, V = np.linalg.eigh(M); return (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T
def rpd(d):
    X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); return X @ X.conj().T + 0.1 * np.eye(d)
d = 4; A, B = rpd(d), rpd(d)
As = sqrtm_psd(A); C = As @ B @ As; c, U = np.linalg.eigh(C); G = U.conj().T @ A @ U
Q = G * np.linalg.inv(G).T
lhs = np.trace(A @ A @ B @ B @ A @ B).real - np.trace(np.linalg.matrix_power(A @ B, 3)).real
rhs = -0.5 * sum((c[i] - c[j]) ** 2 * (c[i] + c[j]) * Q[i, j].real for i in range(d) for j in range(d))
print("identity:", lhs, rhs)
def S(x, d):
    c = np.exp(x[:d]); X = x[d:].reshape(2, d, d); L = np.tril(X[0]) + 1j * np.tril(X[1], -1)
    G = L @ L.conj().T + 1e-9 * np.eye(d); Q = G * np.linalg.inv(G).T
    val = sum((c[i] - c[j]) ** 2 * (c[i] + c[j]) * Q[i, j].real for i in range(d) for j in range(d) if i != j)
    return -val / (np.sum(c) ** 3)
for d in (3, 4, 5):
    best = -np.inf
    for t in range(200):
        r = minimize(S, rng.normal(size=d + 2 * d * d), args=(d,), method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-14})
        best = max(best, -r.fun)
    print(f"d={d}: max of S/(sum c)^3 found = {best:+.4e}   (S <= 0 is the word-wise inequality)")
