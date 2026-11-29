"""Edge squares for the complex 7-variable model (l11,l21,l22,u31,v31,l32,l33; l31 = u31 + i v31).
Complex polynomials are (re, im) pairs of real flint polynomials.  Each complex root f gives real roots Re f, Im f.
Edge 0 (y = z): E = 5 l11^2 [D4 l11^6|w|^2 + D3 l11^4(w*Cw + |w|^4) + D2 l11^2(w*C^2w + (w*Cw)|w|^2) + D1 w*C^3w]
Edge 1 (y = x): E = 5[D4' b3^3|u|^2 + D3'(b3^2 u*C'u + b3|u|^4) + D2'(b3 u*C'^2u + (u*C'u)|u|^2) + D1' u*C'^3u]"""
from fractions import Fraction as Fr
import flint, boxes, sos_cert as SC, blowup_test as BT
model = SC.Model("complex"); ctx = model.ctx
l11, l21, l22, u31, v31, l32, l33 = ctx.gens(); Z0 = 0 * l11
def c(a, b=None): return (a, Z0 if b is None else b)
def add(p, q): return (p[0] + q[0], p[1] + q[1])
def mul(p, q): return (p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0])
def conj(p): return (p[0], -p[1])
def summ(ps):
    out = c(Z0)
    for p in ps: out = add(out, p)
    return out
def absq(p): return p[0] ** 2 + p[1] ** 2
l31 = c(u31, v31)
def roots_of(cplx_list):
    out = []
    for p in cplx_list:
        for part in p:
            if part != 0: out.append(BT.todict(part))
    return out
# ---- edge 0
w = [c(l21), l31]; M = [[c(l21), c(l22), c(Z0)], [l31, c(l32), c(l33)]]
C = [[summ(mul(M[i][t], conj(M[j][t])) for t in range(3)) for j in range(2)] for i in range(2)]
Mhw = [summ(mul(conj(M[i][t]), w[i]) for i in range(2)) for t in range(3)]
Cw = [summ(mul(C[i][j], w[j]) for j in range(2)) for i in range(2)]
MhCw = [summ(mul(conj(M[i][t]), Cw[i]) for i in range(2)) for t in range(3)]
L = c(l11)
R0 = [mul(L, mul(c(l11 ** 3), wi)) for wi in w] + [mul(L, mul(c(l11 ** 2), m)) for m in Mhw] \
   + [mul(L, mul(c(l11 ** 2), mul(w[i], conj(w[j])))) for i in range(2) for j in range(2)] \
   + [mul(L, mul(L, ci)) for ci in Cw] + [mul(L, mul(L, mul(m, conj(wj)))) for m in Mhw for wj in w] + [mul(L, m) for m in MhCw]
W0c = roots_of(R0)
# ---- edge 1
Mp = [[c(l11), c(Z0), c(Z0)], [c(l21), c(l22), c(Z0)]]; r3 = [l31, c(l32), c(l33)]
u = [summ(mul(Mp[j][t], conj(r3[t])) for t in range(3)) for j in range(2)]
Cp = [[summ(mul(Mp[i][t], conj(Mp[j][t])) for t in range(3)) for j in range(2)] for i in range(2)]
Mtu = [summ(mul(conj(Mp[j][t]), u[j]) for j in range(2)) for t in range(3)]
Cu = [summ(mul(Cp[i][j], u[j]) for j in range(2)) for i in range(2)]
MtCu = [summ(mul(conj(Mp[j][t]), Cu[j]) for j in range(2)) for t in range(3)]
R1 = [mul(mul(r3[a], r3[b]), mul(r3[cc], u[j])) for a in range(3) for b in range(3) for cc in range(3) for j in range(2)] \
   + [mul(mul(r3[a], r3[b]), m) for a in range(3) for b in range(3) for m in Mtu] \
   + [mul(r3[a], mul(u[i], u[j])) for a in range(3) for i in range(2) for j in range(2)] \
   + [mul(r3[a], cu) for a in range(3) for cu in Cu] + [mul(m, uj) for m in Mtu for uj in u] + list(MtCu)
W0pc = roots_of(R1)
def quad(Mx, v): return summ(mul(conj(v[i]), mul(Mx[i][j], v[j])) for i in range(2) for j in range(2))[0]
def check(edge, y, z):
    W = boxes.W_polys(model); a = {0: Fr(1), 1: Fr(y), 2: Fr(z)}
    E = boxes.E_of({cl: SC.Dex([a[i] for i in cl]) for cl in boxes.classes}, W)
    fq = lambda x: flint.fmpq(x.numerator, x.denominator)
    if edge == 0:
        C2 = [[summ(mul(C[i][k], C[k][j]) for k in range(2)) for j in range(2)] for i in range(2)]
        C3 = [[summ(mul(C2[i][k], C[k][j]) for k in range(2)) for j in range(2)] for i in range(2)]
        ww = absq(w[0]) + absq(w[1]); Dk = {k: SC.Dex([Fr(1)] * k + [Fr(y)] * (5 - k)) for k in range(1, 5)}
        F = 5 * l11 ** 2 * (fq(Dk[4]) * l11 ** 6 * ww + fq(Dk[3]) * l11 ** 4 * (quad(C, w) + ww ** 2)
                            + fq(Dk[2]) * l11 ** 2 * (quad(C2, w) + quad(C, w) * ww) + fq(Dk[1]) * quad(C3, w))
    else:
        C2 = [[summ(mul(Cp[i][k], Cp[k][j]) for k in range(2)) for j in range(2)] for i in range(2)]
        C3 = [[summ(mul(C2[i][k], Cp[k][j]) for k in range(2)) for j in range(2)] for i in range(2)]
        uu = absq(u[0]) + absq(u[1]); b3 = absq(r3[0]) + l32 ** 2 + l33 ** 2
        Dk = {k: SC.Dex([Fr(z)] * k + [Fr(1)] * (5 - k)) for k in range(1, 5)}
        F = 5 * (fq(Dk[4]) * b3 ** 3 * uu + fq(Dk[3]) * (b3 ** 2 * quad(Cp, u) + b3 * uu ** 2)
                 + fq(Dk[2]) * (b3 * quad(C2, u) + quad(Cp, u) * uu) + fq(Dk[1]) * quad(C3, u))
    Fd = BT.todict(F); return all(E.get(k, 0) == Fd.get(k, 0) for k in set(E) | set(Fd))
if __name__ == "__main__":
    print("complex edge 0 formula (y = z = 1/2) exact:", check(0, Fr(1, 2), Fr(1, 2)))
    print("complex edge 1 formula (y = x = 1, z = 1/3) exact:", check(1, 1, Fr(1, 3)))
    print("complex edge squares: edge 0 ->", len(W0c), "real roots; edge 1 ->", len(W0pc), "real roots")
