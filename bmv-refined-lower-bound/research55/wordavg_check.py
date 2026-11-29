"""Sanity check: the walk formula in walks.py equals the word average A_{5,5}(A,B) - Tr(AB)^5."""
import numpy as np
from walks import pos_neg
def word_avg(X, Y, p, q):
    d = X.shape[0]; I = np.eye(d, dtype=complex); row = [I]
    for j in range(1, q + 1): row.append(Y @ row[-1])
    for i in range(1, p + 1):
        new = [X @ row[0]]
        for j in range(1, q + 1): new.append((i / (i + j)) * (X @ row[j]) + (j / (i + j)) * (Y @ new[j - 1]))
        row = new
    return np.trace(row[q]).real
def check_identity(trials=50):
    rng = np.random.default_rng(1); worst = 0
    for t in range(trials):
        a = np.array([1.0, *sorted(rng.random(2), reverse=True)]); A = np.diag(a).astype(complex)
        G = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); B = G @ G.conj().T
        E = word_avg(A, B, 5, 5) - np.trace(np.linalg.matrix_power(A @ B, 5)).real
        P, N, c = pos_neg(5, 5, a, B); worst = max(worst, abs(E - (P + c * N)) / abs(E))
    print(f"walk formula vs word average: max rel. diff {worst:.1e}"); assert worst < 1e-9
