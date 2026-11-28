"""Mixed certifier: on each box accept if ANY admissible sufficient polynomial has all Bernstein coefficients >= 0.
For C1 and E13 the 'bounded' variants (ratio bounds Y^2 <= 7/3 p23r, Y^2 <= 35 p32r, Y^2 <= 7 e23r) are admissible
only on boxes inside [0,1/2]x[1/2,1] (they are valid sufficient conditions everywhere, but only useful near (0,1))."""
import sys, time
from gmpy2 import mpq
from cert44 import load_alloc, build, to_grid, bernstein_grid
from polys44 import S, V, one, exact_div

def certify_mixed(cands, box, maxdepth, stats, depth=0):
    u0, u1, v0, v1 = box
    stats["boxes"] += 1
    best = None
    for name, g, region in cands:
        if region is not None:
            a0, a1, b0, b1 = region
            if not (u0 >= a0 and u1 <= a1 and v0 >= b0 and v1 <= b1):
                continue
        B = bernstein_grid(g, u0, u1, v0, v1)
        mn = min(min(r) for r in B)
        if mn >= 0:
            stats["used"][name] = stats["used"].get(name, 0) + 1
            if mn == 0: stats["zero"] += 1
            return True
        corners = [B[0][0], B[0][-1], B[-1][0], B[-1][-1]]
        best = (name, [float(c) for c in corners], float(mn))
    if depth >= maxdepth:
        stats["fail"] = ("max depth", [float(x) for x in box], best); return False
    if (u1 - u0) >= (v1 - v0):
        um = (u0 + u1) / 2
        return certify_mixed(cands, (u0, um, v0, v1), maxdepth, stats, depth + 1) and certify_mixed(cands, (um, u1, v0, v1), maxdepth, stats, depth + 1)
    vm = (v0 + v1) / 2
    return certify_mixed(cands, (u0, u1, v0, vm), maxdepth, stats, depth + 1) and certify_mixed(cands, (u0, u1, vm, v1), maxdepth, stats, depth + 1)

def run(path, maxdepth=16):
    t0 = time.time()
    G = build(load_alloc(path)); T = one - S
    h, z0, o1 = mpq(1, 2), mpq(0), mpq(1)
    corner = (z0, h, h, o1)
    jobs = {
      "C1":  [("exact G_C1/(1-S)", to_grid(exact_div(G["C1"], T)), None), ("bounded C1", to_grid(G["C1b"]), corner)],
      "C2":  [("exact G_C2/(S(1-S))", to_grid(exact_div(G["C2"], S * T)), None)],
      "C3":  [("exact G_C3/S", to_grid(exact_div(G["C3"], S)), None)],
      "E13": [("exact G_E13/(S(1-S))", to_grid(exact_div(G["E13"], S * T)), None), ("bounded E13/S", to_grid(exact_div(G["E13b"], S)), corner)],
    }
    ok_all = True
    for key, cands in jobs.items():
        stats = {"boxes": 0, "used": {}, "zero": 0, "fail": None}
        ok = certify_mixed(cands, (z0, o1, z0, o1), maxdepth, stats)
        ok_all &= ok
        print(f"  {key}: {'OK' if ok else 'FAILED'}  boxes={stats['boxes']}  accepted-by={stats['used']}  "
              f"boxes with a zero coefficient={stats['zero']}" + ("" if ok else f"  FAIL={stats['fail']}") + f"  ({time.time()-t0:.1f}s)", flush=True)
    print("ALL FOUR RESOURCE INEQUALITIES CERTIFIED ON [0,1]^2" if ok_all else "NOT CERTIFIED")
    return ok_all

if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "fit_deg2.pkl", int(sys.argv[2]) if len(sys.argv) > 2 else 16)
