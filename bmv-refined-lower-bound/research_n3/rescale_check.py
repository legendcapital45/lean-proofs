"""Check of BMV_RESCALE (overflow-free scale factor in Rfun, Rfun2): single s-box rows with the n = 12-14 settings.

usage:  env <settings> ../.venv/bin/python rescale_check.py n s0:width,s0:width,... modes
  modes "0,1": each row with the original form (0) and with BMV_RESCALE (1); "1": BMV_RESCALE only (n >= 15).
  s0 = "far" is the box w' < e^SMIN.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partB_n as PB
n = int(sys.argv[1]); PB._init(n)
print(f"n = {n}: U = {PB.U}, SMAX = {PB.SMAX}, SMIN = {PB.SMIN}, ORDER = {PB.ORDER}, FARF = {PB.FAR_F}", flush=True)
for item in sys.argv[2].split(","):
    a, w = item.split(":")
    box = (None, PB.SMIN) if a == "far" else (float(a), float(a) + float(w))
    out = []
    for m in sys.argv[3].split(","):
        PB.RESCALE = m == "1"
        t = time.time(); r = PB.sbox(box)
        out.append(f"rescale={m}: row {r[2]:.5f}, d-bound {r[3]:.4g} ({time.time() - t:.0f}s, refined {PB._G.get('nref')})")
    print(f"s-box [{box[0]}, {box[1]}]: " + " | ".join(out), flush=True)
