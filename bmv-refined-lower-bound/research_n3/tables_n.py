"""Rigorous 1-D cell enclosures (Arb, mean-value form) of the functions in the separable form of F2:
   U_k(alpha), V_k(beta) (k = 0,1,2) and rho1hat(tau), on a uniform grid of cells in [lo, 1].
   Enclosure on a cell: g(mid) +- |g'(cell)| h/2, with outward rounding to float64.
usage: python tables_n.py n N [procs]   -> writes tables_n{n}_N{N}.npz"""
import sys, time, functools, numpy as np, sympy as sp, flint
from flint import arb
from multiprocessing import Pool
import separable as S, kernel_n as KN
A, B, C = KN.A, KN.B, KN.C
tau = sp.symbols("tau", positive=True)
from sympy.printing.pycode import PythonCodePrinter
class ArbPrinter(PythonCodePrinter):
    """print exact rationals as Arb balls (never as Python floats)"""
    def _print_Rational(self, e): return f"(arb({e.p})/arb({e.q}))"
    def _print_Half(self, e): return "(arb(1)/arb(2))"
    def _print_Integer(self, e): return f"arb({e.p})"
    def _print_Float(self, e): raise ValueError("float constant in exact expression")
def asqrt(x): return (x if isinstance(x, arb) else arb(x)).sqrt()
import types
MATHNS = types.SimpleNamespace(sqrt=asqrt)
MODS = [{"sqrt": asqrt, "arb": arb, "math": MATHNS}]
LAMB = dict(modules=MODS, printer=ArbPrinter, cse=True)
@functools.lru_cache(None)
def funcs(n):
    p = S.parts(n); d = KN.build(n); out = {}
    for k in range(3):
        out[f"U{k}"] = p["U"][k].subs({C: 1, A: tau})
        out[f"V{k}"] = p["V"][k].subs({C: 1, B: tau})
    out["rho1"] = d["rho1"].subs({B: 1, A: tau})
    return {name: (sp.lambdify(tau, e, **LAMB), sp.lambdify(tau, sp.diff(e, tau), **LAMB)) for name, e in out.items()}
LOWER = {"U0": 0.0, "U1": 0.0, "U2": 0.0, "rho1": 0.0, "V0": 1e-3, "V1": 1e-3, "V2": 1e-3}
def work(args):
    n, name, lo, N, i0, i1 = args
    flint.ctx.prec = 160
    f, fp = funcs(n)[name]
    h = (arb(1) - arb(lo)) / N
    res = np.empty((i1 - i0, 2))
    for i in range(i0, i1):
        a = arb(lo) + i * h; b = a + h; mid = (a + b) / 2
        v = f(mid); dv = fp(a.union(b))
        e = v + dv * (h / 2) * arb(0, 1)                      # mean-value enclosure
        res[i - i0, 0] = np.nextafter(float(e.lower().mid()) if hasattr(e.lower(), "mid") else float(e.lower()), -np.inf)
        res[i - i0, 1] = np.nextafter(float(e.upper().mid()) if hasattr(e.upper(), "mid") else float(e.upper()), np.inf)
    return name, i0, res
if __name__ == "__main__":
    n, N = int(sys.argv[1]), int(sys.argv[2]); procs = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    t0 = time.time(); funcs(n)
    tasks = []
    for name in ("U0", "U1", "U2", "V0", "V1", "V2", "rho1"):
        step = max(1, N // (procs * 4))
        for i0 in range(0, N, step): tasks.append((n, name, LOWER[name], N, i0, min(N, i0 + step)))
    out = {name: np.empty((N, 2)) for name in LOWER}
    with Pool(procs) as pool:
        for name, i0, res in pool.imap_unordered(work, tasks):
            out[name][i0:i0 + len(res)] = res
    np.savez(f"tables_n{n}_N{N}.npz", **{k: v for k, v in out.items()}, **{f"lo_{k}": np.array(LOWER[k]) for k in LOWER})
    for name, arr in out.items():
        w = arr[:, 1] - arr[:, 0]
        print(f"{name}: range [{arr[:,0].min():.4g}, {arr[:,1].max():.4g}], max cell width {w.max():.3g} (at cell {w.argmax()}), median width {np.median(w):.3g}")
    print(f"done in {time.time()-t0:.0f}s")
