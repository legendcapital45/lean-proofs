import os, sys, numpy as np
sys.path.insert(0, os.getcwd())
os.environ["BMV_ORDER"] = "2"
import partB_n as PB
n = int(sys.argv[1]); s0 = float(sys.argv[2]); ds = float(sys.argv[3]); ulist = [float(x) for x in sys.argv[4].split(",")]
PB._init(n); PB._G["diag"] = True
r = PB.sbox2((s0, s0 + ds)); print(f"row {r[2]:.4f}")
for d in PB._G["diag_out"]:
    for uq in ulist:
        i = int(np.argmin(np.abs(d["um"] - d["sign"] * uq)))
        print(f" side {d['sign']:+d} u~{d['um'][i]:+.4f} du {d['du'][i]:.2e} smooth {d['smooth'][i]}: R(m) mid {d['Rv'][i]:+.3e} abs {d['RvA'][i]:.3e} | "
              f"R_s mid {d['Rs'][i]:+.3e} abs {d['RsA'][i]:.3e} | R_u mid {d['Ru'][i]:+.3e} abs {d['RuA'][i]:.3e} | H {d['Hss'][i]:.2e} {d['Hsu'][i]:.2e} {d['Huu'][i]:.2e} | B1 {d['B1'][i]:.2e} B2 {d['B2'][i]:.2e}")
