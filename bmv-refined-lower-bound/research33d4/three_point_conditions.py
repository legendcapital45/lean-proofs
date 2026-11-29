"""3-point condition of the kernel (n = 3) via 2-variable sufficient conditions.  With D(t) = w + 4t and
Q(b,g) = w + b + 3g + 4g(g-b)/(w+g+2b+R),  R = sqrt((w+g)(w+g+4b))  (b <= g), correlations are
rho(b,g) = (b/g) Q(b,g)/sqrt(D(b)D(g)).  For b1 < b2 < b3 the 3x3 kernel matrix is PSD if
 (i)   rho <= 1                         [2-point, certified]
 (ii)  g -> Q(b,g)/(g sqrt(D(g)))  nonincreasing on g >= b        (=> rho13 <= rho12)
 (iii) b -> b Q(b,g)/sqrt(D(b))     nondecreasing on b <= g        (=> rho13 <= rho23)
 (iv') d_b d_g log Q(b,g) <= 0 on b <= g   (=> Q13 Q22 >= Q12 Q23, i.e. rho13 >= rho12 rho23)
Test each numerically on a fine log grid (w = 5a; by homogeneity w in {0, 1})."""
import numpy as np
def Q(w, b, g):
    R = np.sqrt((w + g) * (w + g + 4 * b)); return w + b + 3 * g + 4 * g * (g - b) / (w + g + 2 * b + R)
h = 1e-6
worst = {"ii": -np.inf, "iii": np.inf, "iv": -np.inf, "triple": np.inf}
for w in (0.0, 1.0):
    ts = np.geomspace(1e-4, 1e4, 400)
    for i, b in enumerate(ts):
        for g in ts[i + 1:]:
            f2 = lambda gg: np.log(Q(w, b, gg)) - np.log(gg) - 0.5 * np.log(w + 4 * gg)
            d2 = (f2(g * (1 + h)) - f2(g * (1 - h))) / (2 * h * g)
            f3 = lambda bb: np.log(bb) + np.log(Q(w, bb, g)) - 0.5 * np.log(w + 4 * bb)
            d3 = (f3(b * (1 + h)) - f3(b * (1 - h))) / (2 * h * b)
            lq = lambda bb, gg: np.log(Q(w, bb, gg))
            hb, hg = h * b * 10, h * g * 10
            d4 = (lq(b + hb, g + hg) - lq(b + hb, g - hg) - lq(b - hb, g + hg) + lq(b - hb, g - hg)) / (4 * hb * hg)
            worst["ii"] = max(worst["ii"], d2 * g); worst["iii"] = min(worst["iii"], d3 * b); worst["iv"] = max(worst["iv"], d4 * b * g)
rng = np.random.default_rng(1)
for t in range(200000):
    w = rng.choice([0.0, 1.0, rng.uniform(0, 10)]); x, y, z = np.sort(np.exp(rng.uniform(-9, 9, 3)))
    worst["triple"] = min(worst["triple"], Q(w, x, z) * Q(w, y, y) / (Q(w, x, y) * Q(w, y, z)) - 1)
print("(ii)  max of g*d/dg[log(Q/(g sqrt D))]      (want <= 0):", f"{worst['ii']:+.3e}")
print("(iii) min of b*d/db[log(b Q/sqrt D)]        (want >= 0):", f"{worst['iii']:+.3e}")
print("(iv') max of b g d_b d_g log Q              (want <= 0):", f"{worst['iv']:+.3e}")
print("super-Markov: min of Q13 Q22/(Q12 Q23) - 1  (want >= 0):", f"{worst['triple']:+.3e}")
