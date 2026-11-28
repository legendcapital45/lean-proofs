"""Exact certificate for E_{n,4} (3x3) with the corner-aware allocation of fit4n2.py.
Usage: python cert4n.py n [denominator_limit] [maxdepth]"""
import sys, time, pickle, json
from fractions import Fraction
import flint
from gmpy2 import mpq
from polys4n import build
sys.path.insert(0, "../c44")
from cert44 import to_grid, bernstein_grid

def certify(g, box, maxdepth, stats, depth=0):
    u0, u1, v0, v1 = box
    B = bernstein_grid(g, u0, u1, v0, v1); stats["boxes"] += 1
    mn = min(min(r) for r in B)
    if mn >= 0:
        stats["zero"] += (mn == 0); return True
    corners = [B[0][0], B[0][-1], B[-1][0], B[-1][-1]]
    if min(corners) < 0:
        stats["fail"] = ("negative corner value", [float(x) for x in box], [float(c) for c in corners]); return False
    if depth >= maxdepth:
        stats["fail"] = ("max depth", [float(x) for x in box], float(mn)); return False
    if (u1 - u0) >= (v1 - v0):
        um = (u0 + u1) / 2
        return certify(g, (u0, um, v0, v1), maxdepth, stats, depth + 1) and certify(g, (um, u1, v0, v1), maxdepth, stats, depth + 1)
    vm = (v0 + v1) / 2
    return certify(g, (u0, u1, v0, vm), maxdepth, stats, depth + 1) and certify(g, (u0, u1, vm, v1), maxdepth, stats, depth + 1)

def rounded_alloc(fit, den):
    basis = fit["basis"]; m1 = fit["m1"]
    al = {u: {b: Fraction(float(c)).limit_denominator(den) for b, c in zip(basis, fit[u])} for u in fit["UN"]}
    # restore the exact edge constraints: It13(1,V) = 1, Bt1(1,V) = 1 + m1 V + dS It13(1,V)
    js = sorted(set(j for (i, j) in basis))
    for j in js:
        It = al["It13"]; Bt = al["Bt1"]
        s_other = sum(It[(i, jj)] for (i, jj) in basis if jj == j and i != 0)
        It[(0, j)] = (1 if j == 0 else 0) - s_other
        dIt = sum(i * It[(i, jj)] for (i, jj) in basis if jj == j)
        target = (1 if j == 0 else 0) + (m1 if j == 1 else 0) + dIt
        b_other = sum(Bt[(i, jj)] for (i, jj) in basis if jj == j and i != 0)
        Bt[(0, j)] = target - b_other
    return al

def run(n, den=12, maxdepth=14, fitfile=None):
    t0 = time.time()
    fit = pickle.load(open(fitfile or f"fit2_n{n}.pkl", "rb"))
    ctx, S, V, one, F, k, N = build(n)
    e, m1 = fit["e"], fit["m1"]; e3 = fit.get("e3", e)
    al = {u: {b: Fraction(float(cf)).limit_denominator(den) for b, cf in zip(fit["basis"], fit[u])} for u in fit["UN"]}
    P = {u: sum((ctx.from_dict({(i, j): flint.fmpq(c.numerator, c.denominator)}) for (i, j), c in d.items() if c != 0), 0 * one)
         for u, d in al.items()}
    T = one - S; Y = one - V + V * S; Ye = Y**e; Ym = Y**m1; Ye3 = Y**e3
    def ed(p, q):
        r = p / q; assert r * q == p, "non-exact division"; return r
    A2 = 1 + T * P["Ah2"]; I21 = ed(1 - S * Ye, T) - S * Ye * P["Ah2"]
    IQ3 = 1 + T * P["Ah3"]; I31 = ed(1 - S * S * Ye3 * IQ3 - S * T * Ye * P["B3"], T)
    It1 = P["It"].compose(one, V, ctx=ctx) if hasattr(P["It"], "compose") else None
    It13 = 1 + T * P["It"]
    Bt1 = 1 + m1 * V - It1 + T * P["Bh"]
    P["It13"] = It13; P["Bt1"] = Bt1
    J1 = ed(1 - S * Ym * (T * P["Bt1"] + P["It13"]), T * T)
    # vertex sums (identities)
    assert S * T * Ym * P["Bt1"] + S * Ym * P["It13"] + T * T * J1 == one
    assert S * Ye * A2 + T * I21 == one
    assert S * T * Ye * P["B3"] + S * S * Ye3 * IQ3 + T * I31 == one
    c1, c2, c3 = F["c1"], F["c2"], F["c3"]
    G = {"C1": c1 * F["p23r"] * F["p32r"] - c2**2 * Ye**2 * A2**2 * F["p32r"] - c3**2 * T**2 * Ye**2 * P["B3"]**2 * F["p23r"],
         "C2": c2 * F["p13"] * F["p31"] - c1**2 * S**2 * Ym**2 * P["It13"]**2 * F["p31"] - c3**2 * T**2 * I31**2 * F["p13"],
         "C3": c3 * F["p12r"] * F["p21r"] - c1**2 * S**2 * Ym**2 * P["Bt1"]**2 * F["p21r"] - c2**2 * I21**2 * F["p12r"],
         "E13": F["e13"] * F["e12r"] * F["e23r"] - c1**2 * T**2 * J1**2 * F["e23r"] - c3**2 * S**2 * Ye3**2 * IQ3**2 * F["e12r"]}
    H = {"C1": ed(G["C1"], T), "C2": ed(G["C2"], S * T), "C3": ed(G["C3"], S), "E13": ed(G["E13"], S * T)}
    print(f"n={n} (k={k}, e={e}, m1={m1}, e3={e3}), allocation denominators <= {den}; built in {time.time()-t0:.1f}s; "
          f"degrees: " + ", ".join(f"{c}:{H[c].degrees()}" for c in H), flush=True)
    z0, o1 = mpq(0), mpq(1); ok_all = True
    for cname, poly in H.items():
        stats = {"boxes": 0, "zero": 0, "fail": None}
        ok = certify(to_grid(poly), (z0, o1, z0, o1), maxdepth, stats); ok_all &= ok
        print(f"  {cname}: {'OK' if ok else 'FAILED'}  boxes={stats['boxes']}  boxes with a zero coeff={stats['zero']}"
              + ("" if ok else f"  {stats['fail']}") + f"  ({time.time()-t0:.1f}s)", flush=True)
    print(f"n={n}: " + ("ALL FOUR RESOURCE INEQUALITIES CERTIFIED  =>  E_{%d,4} for 3x3" % n if ok_all else "NOT CERTIFIED"), flush=True)
    if ok_all:
        json.dump({"n": n, "k": k, "e": e, "m1": m1, "e3": e3, **{u: {f"{i},{j}": str(c) for (i, j), c in d.items()} for u, d in al.items()}},
                  open(f"alloc_n{n}.json", "w"), indent=1)
    return ok_all

if __name__ == "__main__":
    n = int(sys.argv[1]); den = int(sys.argv[2]) if len(sys.argv) > 2 else 12; md = int(sys.argv[3]) if len(sys.argv) > 3 else 14
    run(n, den, md)
