"""Independent exact certifier for Hägele's sufficient condition P_n(x,y) >= 0 (d = 3, m = 3),
which implies the refined BMV lower bound E_{n,3} (hence L_{n,3} and L_{3,n}) for 3x3 matrices.

Pipeline (all exact):
  Delta~(x,y,z) = h_n(x,y,z) - N (xyz)^{n/3},  N = binom(n+2,2)      (= N * Delta)
  with x = X^k, y = Y^k, z = 1, k = 1 if 3 | n else 3 (so that (xy)^{n/3} is a monomial).
  dx = D~(x,x,1), dy = D~(y,y,1), D0 = D~(x,y,1),
  Q = D~(y,y,x) D~(1,1,x) + D~(x,x,y) D~(1,1,y),  D = D0^2 - dx dy,  T = D0 (dx+dy) + 2 dx dy,
  P = Q T^2 - D^2 (dx+dy)^2   (= N^6 P_n),     R = P / ((Y-X)^2 (1-Y)^2)   (exact).
  Show R > 0 on {0 <= X <= Y <= 1} minus the two corners, via three charts and Bernstein
  coefficients with adaptive subdivision.
Usage: python cert.py n [max_depth]
"""
import sys, time
from math import comb
import flint
from gmpy2 import mpq, mpz

def build_R(n):
    k = 1 if n % 3 == 0 else 3
    N = comb(n + 2, 2)
    ctx = flint.fmpz_mpoly_ctx.get(("X", "Y"), "lex")
    X, Y = ctx.gens()
    def Dt(e1, e2, e3):
        d = {}
        for c1 in range(n + 1):
            for c2 in range(n + 1 - c1):
                c3 = n - c1 - c2
                ex = k * (c1 * e1[0] + c2 * e2[0] + c3 * e3[0])
                ey = k * (c1 * e1[1] + c2 * e2[1] + c3 * e3[1])
                d[(ex, ey)] = d.get((ex, ey), 0) + 1
        g = k * n // 3
        key = (g * (e1[0] + e2[0] + e3[0]), g * (e1[1] + e2[1] + e3[1]))
        d[key] = d.get(key, 0) - N
        return ctx.from_dict({kk: v for kk, v in d.items() if v != 0})
    xX, yY, one = (1, 0), (0, 1), (0, 0)
    dx, dy, D0 = Dt(xX, xX, one), Dt(yY, yY, one), Dt(xX, yY, one)
    Q = Dt(yY, yY, xX) * Dt(one, one, xX) + Dt(xX, xX, yY) * Dt(one, one, yY)
    D = D0 * D0 - dx * dy
    s = dx + dy
    T = D0 * s + 2 * dx * dy
    P = Q * T * T - D * D * s * s
    fac = (Y - X) ** 2 * (1 - Y) ** 2
    R = P / fac
    assert R * fac == P, "division not exact"
    return R, P, ctx, k, N

def lowest_degree(dct):
    return min(i + j for (i, j) in dct)

def charts(R, ctx):
    """Return the three chart polynomials as dicts {(i,j): int} on their boxes."""
    d = R.to_dict()
    w0 = lowest_degree(d)
    # Chart II: X = r Y, divide by Y^w0, (r, Y) in [0,1] x [0,1/2]
    c2 = {}
    for (i, j), v in d.items():
        key = (i, i + j - w0)
        c2[key] = c2.get(key, 0) + int(v)
    c2 = {kk: v for kk, v in c2.items() if v != 0}
    # Chart I: X = 1 - a - b, Y = 1 - b ; then a = s t, b = s (1 - t), divide by s^w1
    ctx_ab = flint.fmpz_mpoly_ctx.get(("a", "b"), "lex")
    a, b = ctx_ab.gens()
    Rab = R.compose(1 - a - b, 1 - b, ctx=ctx_ab)
    dab = Rab.to_dict()
    w1 = lowest_degree(dab)
    ctx_st = flint.fmpz_mpoly_ctx.get(("s", "t"), "lex")
    s, t = ctx_st.gens()
    Rst = Rab.compose(s * t, s - s * t, ctx=ctx_st)
    Rst = Rst / (s ** w1)
    c1 = {kk: int(v) for kk, v in Rst.to_dict().items()}
    c3 = {kk: int(v) for kk, v in d.items()}
    return c1, c2, c3, w0, w1

def to_grid(dct):
    du = max(i for i, j in dct); dv = max(j for i, j in dct)
    g = [[mpq(0)] * (dv + 1) for _ in range(du + 1)]
    for (i, j), v in dct.items():
        g[i][j] = mpq(v)
    return g

def taylor_shift(a, t0, h):
    """coefficients of p(t0 + h*s) in s, where p has coefficients a (low->high)."""
    b = list(a); m = len(b) - 1
    for kk in range(m):
        for i in range(m - 1, kk - 1, -1):
            b[i] += t0 * b[i + 1]
    hp = mpq(1); out = []
    for i in range(m + 1):
        out.append(b[i] * hp); hp *= h
    return out

def to_bernstein(a):
    m = len(a) - 1
    return [sum(mpq(comb(kk, i), comb(m, i)) * a[i] for i in range(kk + 1)) for kk in range(m + 1)]

def bernstein_grid(g, u0, u1, v0, v1):
    du = len(g) - 1; dv = len(g[0]) - 1
    # shift/convert along u (columns)
    cols = []
    for j in range(dv + 1):
        col = [g[i][j] for i in range(du + 1)]
        cols.append(to_bernstein(taylor_shift(col, u0, u1 - u0)))
    rows = []
    for i in range(du + 1):
        row = [cols[j][i] for j in range(dv + 1)]
        rows.append(to_bernstein(taylor_shift(row, v0, v1 - v0)))
    return rows

def certify_box(g, box, depth, maxdepth, stats):
    u0, u1, v0, v1 = box
    B = bernstein_grid(g, u0, u1, v0, v1)
    mn = min(min(r) for r in B)
    stats['boxes'] += 1
    if mn > 0:
        stats['min'] = mn if stats['min'] is None else min(stats['min'], mn)
        return True
    # corner coefficients are exact values; a nonpositive corner value is a genuine failure
    corners = [B[0][0], B[0][-1], B[-1][0], B[-1][-1]]
    if min(corners) <= 0:
        stats['fail'] = (box, [float(c) for c in corners])
        return False
    if depth >= maxdepth:
        stats['fail'] = (box, float(mn))
        return False
    if (u1 - u0) >= (v1 - v0):
        um = (u0 + u1) / 2
        return (certify_box(g, (u0, um, v0, v1), depth + 1, maxdepth, stats) and
                certify_box(g, (um, u1, v0, v1), depth + 1, maxdepth, stats))
    vm = (v0 + v1) / 2
    return (certify_box(g, (u0, u1, v0, vm), depth + 1, maxdepth, stats) and
            certify_box(g, (u0, u1, vm, v1), depth + 1, maxdepth, stats))

def main():
    n = int(sys.argv[1]); maxdepth = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    t0 = time.time()
    R, P, ctx, k, N = build_R(n)
    dR = R.to_dict()
    print(f"n={n}: k={k}, N={N}, deg P={P.total_degree()}, deg R={R.total_degree()}, terms R={len(dR)}  ({time.time()-t0:.1f}s)", flush=True)
    c1, c2, c3, w0, w1 = charts(R, ctx)
    print(f"  orders of corner zeros: w0={w0} (at (0,0)), w1={w1} (at (1,1))", flush=True)
    h = mpq(1, 2)
    jobs = [("I   (s,t) in [0,1/2]x[0,1]  R/s^w1", c1, (mpq(0), h, mpq(0), mpq(1))),
            ("II  (r,Y) in [0,1]x[0,1/2]  R(rY,Y)/Y^w0", c2, (mpq(0), mpq(1), mpq(0), h)),
            ("III (X,Y) in [0,1/2]x[1/2,1] R", c3, (mpq(0), h, h, mpq(1)))]
    ok_all = True
    for name, poly, box in jobs:
        stats = {'boxes': 0, 'min': None, 'fail': None}
        ok = certify_box(to_grid(poly), box, 0, maxdepth, stats)
        ok_all &= ok
        mn = stats['min']
        print(f"  chart {name}: {'OK' if ok else 'FAILED'}  boxes={stats['boxes']}  "
              f"min Bernstein coeff={'%s ~ %.3e' % (mn, float(mn)) if mn is not None and ok else stats['fail']}  ({time.time()-t0:.1f}s)", flush=True)
    print(f"n={n}: {'CERTIFIED  P_n >= 0 on 0<=x<=y<=1' if ok_all else 'NOT CERTIFIED'}", flush=True)

if __name__ == "__main__":
    main()
