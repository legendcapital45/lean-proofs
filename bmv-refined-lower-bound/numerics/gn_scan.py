# Check Hägele's sufficient conditions G_n >= 0 and P_n >= 0 (d=3, m=3) for many n, high precision.
import mpmath as mp, sys
mp.mp.dps = 60
def kappa(x,y,z,n):
    N=mp.binomial(n+2,2); s=mp.mpf(0)
    # h_n(x,y,z) = sum_{c1+c2<=n} x^c1 y^c2 z^(n-c1-c2)
    for c1 in range(n+1):
        xp=x**c1
        for c2 in range(n+1-c1):
            s+=xp*(y**c2)*(z**(n-c1-c2))
    return s/N
def Delta(x,y,z,n):
    return kappa(x,y,z,n)-(x*y*z)**(mp.mpf(n)/3)
def G(x,y,n):  # G_n(x,y,1)
    z=mp.mpf(1)
    d=lambda p,q,r: Delta(p,q,r,n)
    S3=mp.sqrt(max(d(x,x,z)*d(y,y,z),0)); S1=mp.sqrt(max(d(y,y,x)*d(z,z,x),0)); S2=mp.sqrt(max(d(x,x,y)*d(z,z,y),0))
    D0=d(x,y,z)
    return S1+S2+S3-D0, D0
def P(x,y,n):
    d=lambda p,q,r: Delta(p,q,r,n)
    dx=d(x,x,1); dy=d(y,y,1); D0=d(x,y,1)
    Q=d(y,y,x)*d(1,1,x)+d(x,x,y)*d(1,1,y)
    D=D0**2-dx*dy; T=D0*(dx+dy)+2*dx*dy
    return Q*T**2-D**2*(dx+dy)**2, Q*T**2
ns=[int(a) for a in sys.argv[1:]] or [3,4,5,6,7,8,10,12,15,20,25,30,40]
grid=[mp.mpf(i)/40 for i in range(0,40)]
for n in ns:
    worstG=mp.inf; worstP=mp.inf; argG=argP=None
    for i,x in enumerate(grid):
        for y in grid[i+1:]:
            g,D0=G(x,y,n)
            rg=g/D0 if D0>0 else g
            if rg<worstG: worstG, argG = rg, (float(x),float(y))
            p,scale=P(x,y,n)
            rp=p/scale if scale>0 else p
            if rp<worstP: worstP, argP = rp, (float(x),float(y))
    print(f"n={n:3d}: min G_n/Delta0 = {mp.nstr(worstG,6):>12} at {argG};   min P_n/(Q T'^2) = {mp.nstr(worstP,6):>12} at {argP}", flush=True)
