"""PART (B), rigorous (Arb):  sup_{w' >= 0} B(w') < 1, where (log coordinates, homogeneity)
   B(w') = int_R | Phi(w',u) - dt(w') dt(w' e^{-u}) k(u) | du ,
   Phi(w,u) = F2_w(min(1,e^u), max(1,e^u)) e^{u/2} / sqrt(rho1_w(1) rho1_w(e^u)),
   k(u) = (kappa(u) + ETA e^{-LAM|u|})/c0,  dt(v)^2 = [F2_v(1,1)/rho1_v(1)] c0/kappa(0).
Then T_1 = D conv(k) D + R with D conv(k) D PSD (part A) and ||R|| <= sup B (Schur test), so T_1 >= -sup B > -1.
(B0) lemma rho1 >= c0 (exact polynomial check);  (B1) box enclosures for w' in [0, W0];  (B2) tails |u| > U;
(B3) w' >= W0 via explicit bounds."""
import sys, time, math, sympy as sp, flint
from flint import arb
from multiprocessing import Pool
flint.ctx.prec = 64
ETA, LAM = arb(1) / 4, arb(30)
c0 = 17 * arb(5).sqrt() / 125; kap0 = 48 * arb(5).sqrt() / 625
U, HU, W0, WMIN, RATIO = 40, arb(1) / 50, 10**8, (-arb(60)).exp(), arb(201) / 200
def rho1(x, w): return (17*x**3 + 33*x**2*w + 21*x*w**2 + 3*w**3) / (5 * ((x + w) * (5*x + w))**(arb(3)/2))
def F2(m, M, w):
    N = 42*M**2*m**2 + 15*M**2*m*w + M**2*w**2 + 18*M*m**3 + 78*M*m**2*w + 26*M*m*w**2 + 2*M*w**3 + 24*m**3*w + 34*m**2*w**2 + 11*m*w**3 + w**4
    return 4 * N / (5 * (M + w)**(arb(3)/2) * (M + 4*m + w)**(arb(7)/2))
def g(u): r = (-u).exp(); return (-u/2).exp() * (arb(24)/5) * r*r * (7 + 3*r) / (1 + 4*r)**(arb(7)/2)
def nonneg(x):
    # valid enclosure of a quantity known to be >= 0: drop the negative part produced by rounding
    return x if x.lower() >= 0 else arb(0).union(x.upper())
def dt(v): return nonneg(F2(arb(1), arb(1), v) / rho1(arb(1), v) * c0 / kap0).sqrt()
def absR_upper(W, Ub, neg):
    y = Ub.exp()
    m, M = (y, arb(1)) if neg else (arb(1), y)
    Phi = F2(m, M, W) * (Ub / 2).exp() / (rho1(arb(1), W) * rho1(y, W)).sqrt()
    au = -Ub if neg else Ub
    k = (g(au) + ETA * (-LAM * au).exp()) / c0
    R = Phi - dt(W) * dt(W * (-Ub).exp()) * k
    return abs(R).upper()
def box_endpoints(kk):
    # box kk = [WMIN*RATIO^kk, WMIN*RATIO^(kk+1)];  kk = -1 is [0, WMIN]
    if kk < 0: return arb(0), WMIN
    return WMIN * RATIO**kk, WMIN * RATIO**(kk + 1)
def B_of_wbox(kk):
    wlo, whi = box_endpoints(kk)
    W = arb(wlo).union(arb(whi))
    s = arb(0); nb = int(round(U * 50))
    for j in range(nb):
        for neg in (True, False):
            lo = arb(j) * HU
            Ub = (-(lo + HU)).union(-lo) if neg else lo.union(lo + HU)
            s += HU * absR_upper(W, Ub, neg)
    return float(s.upper()), float(arb(wlo).mid().str(radius=False)) if False else float(str(arb(wlo).mid()).strip("[]").split(" ")[0]), float(str(arb(whi).mid()).strip("[]").split(" ")[0])
if __name__ == "__main__":
    t0 = time.time()
    # (B0) rho1 >= c0 :  (17t^3+33t^2+21t+3)^2 * 125^2 - 17^2*5*25 (t+1)^3 (5t+1)^3 >= 0 for t >= 0  (t = x/w)
    t = sp.symbols("t", nonnegative=True)
    Pt = sp.expand((17*t**3 + 33*t**2 + 21*t + 3)**2 * 125**2 - 17**2 * 5 * 25 * (t + 1)**3 * (5*t + 1)**3)
    coeffs = sp.Poly(Pt, t).all_coeffs()
    print("(B0) rho1 >= c0: polynomial", sp.factor(Pt), "| all coefficients >= 0:", all(c >= 0 for c in coeffs), flush=True)
    # w-boxes
    K = 0
    while (WMIN * RATIO**K).lower() < W0: K += 1
    idx = list(range(-1, K)); boxes = [box_endpoints(kk) for kk in idx]
    print(f"(B1) {len(boxes)} w'-boxes on [0, {W0}], u-boxes of width {HU} on [-{U},{U}]", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        res = pool.map(B_of_wbox, idx, chunksize=8)
    worst = max(res, key=lambda r: r[0])
    print(f"(B1) max over w'-boxes of the enclosed integral over [-{U},{U}]: {worst[0]:.5f} (box w' in [{worst[1]:.3g},{worst[2]:.3g}])  ({time.time()-t0:.0f}s)", flush=True)
    # (B2) tails |u| > U, valid for all w' in [0, W0]
    Wall = arb(0).union(arb(W0))
    mball = arb(0).union((-arb(U)).exp())
    supF2low = max(float(F2(arb(0).union((-arb(U)).exp()), arb(1), arb(a).union(arb(b))).upper()) for a, b in boxes)
    tail_neg = supF2low * 2 * math.exp(-U / 2) / float(c0.lower())
    z = arb(0).union((-arb(U)).exp())
    def Nscaled(w): return (42 + 15*w + w**2) + z*(18 + 78*w + 26*w**2 + 2*w**3) + z**2*(24*w + 34*w**2 + 11*w**3 + w**4)
    Bplus = max(float((4 * Nscaled(arb(a).union(arb(b))) / (5 * (1 + arb(a).union(arb(b))*z)**(arb(3)/2) * (1 + 4*z + arb(a).union(arb(b))*z)**(arb(7)/2))).upper()) for a, b in boxes)
    tail_pos = Bplus * math.exp(-2.5 * U) / (2.5 * float(c0.lower()))
    Dmax2 = max(float((F2(arb(1), arb(1), arb(a).union(arb(b))) / rho1(arb(1), arb(a).union(arb(b))) * c0 / kap0).upper()) for a, b in boxes)
    Dmax2 = max(Dmax2, 48.0 / (W0 * float(kap0.lower())))     # v >= W0: F2(1,1;v) <= 48/(1+v), rho1 >= c0
    tail_P = Dmax2 * 2 * (48 * 0.4 * math.exp(-2.5 * U) + float((ETA / LAM).upper()) * math.exp(-30 * U)) / float(c0.lower())
    tails = tail_neg + tail_pos + tail_P
    print(f"(B2) tails |u|>{U}: Phi_- <= {tail_neg:.3e}, Phi_+ <= {tail_pos:.3e}, P <= {tail_P:.3e}  (Dmax^2 <= {Dmax2:.4f})", flush=True)
    # (B3) w' >= W0: B <= int Phi + dt(w') Dmax int k ;  int Phi <= w'^{-1/2} I(1/w')/c0,  I(v) <= (4/5)(1+27v)(3pi/8) + 2 sqrt(v)
    v = 1.0 / W0
    intPhi = W0**-0.5 * ((4/5) * (1 + 27*v) * (3*math.pi/8) + 2*math.sqrt(v)) / float(c0.lower())
    import partA_consts as PC
    intk = (PC.khat0_upper + 2 * float((ETA / LAM).upper())) / float(c0.lower())
    dtW = math.sqrt(48.0 / (W0 * float(kap0.lower())))
    B3 = intPhi + dtW * math.sqrt(Dmax2) * intk
    print(f"(B3) w' >= {W0}: B(w') <= {B3:.4e}", flush=True)
    total = max(worst[0] + tails, B3)
    print(f"RESULT: sup_w' B(w') <= {total:.5f}", "< 1  =>  PART (B) VERIFIED" if total < 1 else ">= 1  => FAILED", f"({time.time()-t0:.0f}s)")
