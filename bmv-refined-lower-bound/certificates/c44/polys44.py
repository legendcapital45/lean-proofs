"""Exact polynomial data for the (4,4), 3x3 certificate.
Coordinates on the unit square: x = 1, z = 1 - V, y = 1 - V + V*S   (S = (y-z)/(x-z), V = 1 - z/x).
D(a,b,c,d) = h_4(a,b,c,d)/35 - abcd  (Hagele's Delta for n = m = 4).  Every D used here vanishes to
order 2 at V = 0, and Dh := D / V^2 is a polynomial.
"""
import flint
ctx = flint.fmpq_mpoly_ctx.get(("S", "V"), "lex")
S, V = ctx.gens()
one = ctx.from_dict({(0, 0): 1})
X = one; Z = one - V; Y = one - V + V * S

def h4(*xs):
    c = [one, 0 * one, 0 * one, 0 * one, 0 * one]
    for x in xs:
        for k in range(1, 5):
            c[k] = c[k] + x * c[k - 1]
    return c[4]

def D(a, b, c, d):
    return h4(a, b, c, d) / 35 - a * b * c * d

def exact_div(p, q):
    r = p / q
    assert r * q == p, "non-exact division"
    return r

V2 = V * V
names = dict(c1=(X, X, Y, Z), c2=(Y, Y, X, Z), c3=(Z, Z, X, Y),
             p12=(X, X, X, Y), p13=(X, X, X, Z), p21=(Y, Y, Y, X), p23=(Y, Y, Y, Z),
             p31=(Z, Z, Z, X), p32=(Z, Z, Z, Y), e12=(X, X, Y, Y), e13=(X, X, Z, Z), e23=(Y, Y, Z, Z))
H = {k: exact_div(D(*v), V2) for k, v in names.items()}
# explicit vanishing factors on the tight edges
T = 1 - S
F = dict(H)
for k in ("p12", "p21", "e12"):
    F[k + "r"] = exact_div(H[k], T * T)          # vanish to order 2 at S = 1 (x = y)
for k in ("p23", "p32", "e23"):
    F[k + "r"] = exact_div(H[k], S * S)          # vanish to order 2 at S = 0 (y = z)
if __name__ == "__main__":
    for k, p in F.items():
        print(k, "deg", p.degrees(), "terms", len(p.to_dict()))
