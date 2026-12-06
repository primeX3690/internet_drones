import json, numpy as np, itertools
from fastsim import *; from siteconf import *
F=forcing(6,71,True)
rows=[]
SC=[("baseline",dict(),1.0),("structure +30%",dict(),1.3),("structure -30%",dict(),0.7),
    ("pack 250 Wh/kg",dict(batt_wh_kg=250.0),1.0),("pack 450 Wh/kg",dict(batt_wh_kg=450.0),1.0),("cells 20%",dict(solar_eff=0.20),1.0)]
for name,over,sk in SC:
    best=None
    for b,B in itertools.product((11,12,13,14,15),(12,15,18,22)):
        ac=airframe(b,18,B,struct_k=0.035*sk,**over); m=metrics(run(ac,*F))
        if m["surv_min"]>=0.985 and (best is None or ac.mass<best["mass"]): best=dict(span=b,batt_kg=B,mass=ac.mass,surv_min=m["surv_min"],surv_mean=m["surv_mean"])
    rows.append(dict(scenario=name,best=best)); print(name,best,flush=True)
    json.dump(rows,open("mass_sens.json","w"),indent=1)
