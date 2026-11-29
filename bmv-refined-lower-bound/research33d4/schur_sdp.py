"""Finite Schur-type certificate for E_{n,3} at given eigenvalues a_1..a_d (any d):
find real symmetric PSD Theta^(i) (indexed by j,k != i) with Theta^(i)_jj = D(a_j,a_j,a_i) and, for every triple
{i,j,k} of distinct indices, Theta^(i)_jk + Theta^(j)_ki + Theta^(k)_ij = D(a_i,a_j,a_k).
Then E = 3 sum_i b_i^*(Theta^(i) o B) b_i >= 0 for every PSD B (Schur product theorem).
We maximise t such that all Theta^(i) - t*diag(Theta^(i)) are PSD; t >= 0 means feasible."""
import itertools, numpy as np, cvxpy as cp
from math import comb
def h(n, a, b, c):
    s = 0.0
    for i in range(n + 1):
        for j in range(n + 1 - i): s += a**i * b**j * c**(n - i - j)
    return s
def D(n, a, b, c): return h(n, a, b, c) / comb(n + 2, 2) - (a * b * c) ** (n / 3)
def margin(n, a, side_split=False):
    d = len(a); idx = {i: [j for j in range(d) if j != i] for i in range(d)}
    Th = {i: cp.Variable((d - 1, d - 1), symmetric=True) for i in range(d)}
    t = cp.Variable(); cons = [t <= 1]
    for i in range(d):
        dg = np.array([D(n, a[j], a[j], a[i]) for j in idx[i]])
        cons += [cp.diag(Th[i]) == dg]
        cons += [Th[i] - t * np.diag(dg) >> 0]
    pos = lambda i, j: idx[i].index(j)
    if side_split:   # no weight on the middle centre: entries for pairs on opposite sides of a_i vanish
        for i in range(d):
            for j in idx[i]:
                for k in idx[i]:
                    if j < k and (a[j] - a[i]) * (a[k] - a[i]) < 0: cons.append(Th[i][pos(i, j), pos(i, k)] == 0)
    for i, j, k in itertools.combinations(range(d), 3):
        cons.append(Th[i][pos(i, j), pos(i, k)] + Th[j][pos(j, k), pos(j, i)] + Th[k][pos(k, i), pos(k, j)] == D(n, a[i], a[j], a[k]))
    pr = cp.Problem(cp.Maximize(t), cons)
    try: pr.solve(solver=cp.CLARABEL)
    except Exception: pr.solve(solver=cp.SCS, max_iters=50000)
    return pr.status, (t.value if t.value is not None else None)
if __name__ == "__main__":
  rng = np.random.default_rng(2)
  for n in (3, 4):
      for d in (3, 4, 5, 6):
          worst = np.inf; warg = None; bad = 0
          for trial in range(150 if d <= 5 else 60):
              kind = trial % 3
              if kind == 0: a = np.sort(rng.uniform(0, 1, d))[::-1]
              elif kind == 1: a = np.sort(np.exp(rng.normal(0, 2, d)))[::-1]
              else: a = np.sort(1 + rng.normal(0, 1, d) * np.exp(rng.uniform(-5, 0, d)))[::-1]; a = np.abs(a)
              a = a / a[0]
              st, tv = margin(n, a)
              if tv is None or st not in ("optimal", "optimal_inaccurate"): bad += 1; continue
              if tv < worst: worst, warg = tv, a
          print(f"n={n} d={d}: worst Schur-certificate margin t = {worst:+.4e} ({bad} solver failures)  at a = {np.round(warg, 4)}", flush=True)
