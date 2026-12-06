import json, numpy as np, sys, time
from fastsim import *; from siteconf import *
print("clear-sky 24h mean at 9.5N:", round(clear_mean_24h(),1), "W/m2 ->cloud factor mean", round(IRR_MEAN/clear_mean_24h(),3), "hotel", round(HOTEL_W,1), "W", flush=True)
N=8
F = {"base": forcing(N, 11, False), "stress": forcing(N, 12, True)}
rows=[]; t0=time.time()
for AR in (20,25):
  for b in (9,10,11,12,13,14,16):
    for B in (8,10,12,15,18,22):
        ac = airframe(b, AR, B)
        rec=dict(AR=AR, span=b, batt_kg=B, mass=ac.mass, S=ac.S, Pmin=float(ac.p_level()[0]), Vmp=float(ac.p_level()[1]))
        for k,(w,g) in F.items():
            m = metrics(run(ac,w,g)); rec.update({f"{k}_{x}":v for x,v in m.items()})
        rows.append(rec)
    print("AR",AR,"done", round(time.time()-t0), "s", flush=True)
json.dump(rows, open("design_sweep2.json","w"), indent=1)
