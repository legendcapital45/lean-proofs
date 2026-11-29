"""E_{3,3} in any dimension d is the trace inequality
    F(A,B) = Tr A^3B^3 + 2 Re Tr A^2B^2AB - 3 Tr (AB)^3 >= 0      (A, B PSD),
since A_{3,3}(A,B) - Tr(AB)^3 = (3/10) F(A,B).  Check the identity, then hunt for violations numerically
(adversarial local search over complex PSD A, B of size d), and test the word-wise version
Re Tr A^2B^2AB >= Tr (AB)^3 on its own."""
import itertools, numpy as np
from scipy.optimize import minimize
rng = np.random.default_rng(1)
def words_avg(A, B, n, m):
    tot = 0; cnt = 0
    for pos in itertools.combinations(range(n + m), n):
        M = np.eye(A.shape[0], dtype=complex)
        for t in range(n + m): M = M @ (A if t in pos else B)
        tot += np.trace(M); cnt += 1
    return (tot / cnt).real
def F(A, B):
    A2, A3, B2, B3 = A @ A, A @ A @ A, B @ B, B @ B @ B; AB = A @ B
    return (np.trace(A3 @ B3) + 2 * np.trace(A2 @ B2 @ A @ B).real - 3 * np.trace(AB @ AB @ AB)).real
def rpsd(d):
    X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); return X @ X.conj().T
A, B = rpsd(4), rpsd(4)
print("identity check:", words_avg(A, B, 3, 3) - np.trace(np.linalg.matrix_power(A @ B, 3)).real, 0.3 * F(A, B))
def unpack(x, d):
    k = d * d
    def mk(v):
        L = np.zeros((d, d), complex); idx = 0
        for i in range(d):
            for j in range(i + 1):
                L[i, j] = v[idx] + (1j * v[idx + 1] if i != j else 0); idx += 2 if i != j else 1
        return L @ L.conj().T
    n1 = d + d * (d - 1)
    return mk(x[:n1]), mk(x[n1:2 * n1])
def obj(x, d, which):
    A, B = unpack(x, d); s = np.linalg.norm(A) ** 3 * np.linalg.norm(B) ** 3 + 1e-300
    if which == "F": return F(A, B) / s
    A2, B2, AB = A @ A, B @ B, A @ B
    return (np.trace(A2 @ B2 @ A @ B).real - np.trace(AB @ AB @ AB).real) / s
for d in (2, 3, 4, 5, 6):
    n1 = d + d * (d - 1)
    for which in ("F", "word"):
        best = np.inf
        for trial in range(60 if d <= 4 else 30):
            x0 = rng.normal(size=2 * n1)
            r = minimize(obj, x0, args=(d, which), method="BFGS", options={"maxiter": 3000})
            best = min(best, r.fun)
        print(f"d={d}  min of {'F/(|A|^3|B|^3)' if which=='F' else '(Re Tr A2B2AB - Tr(AB)^3)/norms'}: {best:+.3e}", flush=True)
