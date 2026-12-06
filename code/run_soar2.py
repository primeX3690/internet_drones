import pickle, sys, numpy as np
from aircraft import *; from soaring_opt import *
from siteconf import airframe
tag=sys.argv[1]; invL=float(sys.argv[2]); span=float(sys.argv[3]); AR=float(sys.argv[4]); B=float(sys.argv[5])
ac=airframe(span,AR,B); print("airframe",ac.mass,ac.S,flush=True)
out={}; guess=None
for W in [22,20,18,16,14,12]:
    Hs=0.021*W**2                       # fully-developed sea (upper bound)
    r=solve_cycle(ac,W,N=60,guess=guess,invL=invL,hmin_clear=2.0+0.5*Hs,Vmin=9.0,nmax=2.5)
    print(f"{tag} W10={W} hmin_clear={2+0.5*Hs:.1f} {r['status']} P={r['Pmean_W']:.1f} T={r['T']:.1f} h=[{r['hmin']:.1f},{r['hmax']:.1f}] dx={r['dx']:.0f}",flush=True)
    if r["ok"]: guess=(r["X"],r["U"],r["T"])
    out[W]=r
    pickle.dump(out,open(f"soar2_{tag}.pkl","wb"))
