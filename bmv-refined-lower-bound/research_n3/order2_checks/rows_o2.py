import os, sys, time
sys.path.insert(0, os.getcwd())
os.environ["BMV_ORDER"] = "2"
import partB_n as PB
n = int(sys.argv[1]); PB._init(n)
for item in sys.argv[2].split(","):
    s0, w = (float(x) for x in item.split(":"))
    t = time.time(); r = PB.sbox((s0, s0 + w))
    print(f"s-box [{s0}, +{w:.6f}]: row {r[2]:.4f}  ({time.time() - t:.1f}s, refined {PB._G.get('nref')})", flush=True)
