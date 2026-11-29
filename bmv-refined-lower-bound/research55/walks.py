"""Shared helpers for the (n,m) = (5,5), 3x3 study.
E_{n,m}(A,B) = A_{n,m}(A,B) - Tr(A^{n/m}B)^m = sum over closed m-walks i of w_B(i) * Delta(a_i),
Delta(x_1..x_m) = h_n(x)/C(n+m-1,m-1) - prod x^{n/m}  (Hagele's path expansion).
For d = 3 a walk's weight is  prod(beta loops) * prod(|b_ij| per edge step) * e^{i*winding*phi},
phi = arg(b12 b23 b31).  For m <= 5 the winding is 0 or +-1."""
import itertools
import numpy as np
from math import comb
from collections import defaultdict
E3 = [(0, 1), (0, 2), (1, 2)]
def eidx(i, j): return E3.index((min(i, j), max(i, j)))
def Delta(n, m, xs):
    c = [1.0] + [0.0] * n
    for x in xs:
        for k in range(1, n + 1): c[k] += x * c[k - 1]
    return c[n] / comb(n + m - 1, m - 1) - float(np.prod(xs)) ** (n / m)
def walk_classes(m):
    """(loop counts per vertex, edge-step counts per edge, |winding|, vertex multiset) -> number of walks"""
    out = defaultdict(int)
    for w in itertools.product(range(3), repeat=m):
        loops = [0, 0, 0]; steps = [0, 0, 0]; flow = 0
        for t in range(m):
            i, j = w[t], w[(t + 1) % m]
            if i == j: loops[i] += 1
            else:
                steps[eidx(i, j)] += 1
                flow += 1 if (i, j) in [(0, 1), (1, 2), (2, 0)] else -1
        assert flow % 3 == 0
        out[(tuple(loops), tuple(steps), abs(flow // 3), tuple(sorted(w)))] += 1
    return out
def pos_neg(n, m, a, B):
    """E = pos + cos(phi)*neg for Hermitian B (requires m <= 5); returns (pos, neg_abs, cosphi)."""
    beta = np.diag(B).real; rho = [abs(B[0, 1]), abs(B[0, 2]), abs(B[1, 2])]
    T = B[0, 1] * B[1, 2] * B[2, 0]; cph = (T / abs(T)).real if abs(T) > 0 else 1.0
    P = N = 0.0
    for (loops, steps, wind, ms), cnt in walk_classes(m).items():
        mon = cnt * np.prod([beta[i]**loops[i] for i in range(3)]) * np.prod([rho[e]**steps[e] for e in range(3)])
        val = mon * Delta(n, m, [a[i] for i in ms])
        if wind == 0: P += val
        elif wind == 1: N += val
        else: raise ValueError("winding 2 needs m >= 6")
    return P, N, cph
