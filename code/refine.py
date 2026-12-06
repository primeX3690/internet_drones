import json, numpy as np
from fastsim import *; from siteconf import *
N=24
F={"base":forcing(N,21,False),"stress":forcing(N,22,True)}
cands=[]
for AR in (15,18,20,25):
  for b in (11,12,13,14):
    for B in (10,12,14):
      cands.append((AR,b,B))
rows=[]
for AR,b,B in cands:
    ac=airframe(b,AR,B); rec=dict(AR=AR,span=b,batt_kg=B,mass=ac.mass,S=ac.S,Pmin=float(ac.p_level()[0]))
    for k,(w,g) in F.items():
        for pc in (300,500):
            m=metrics(run(ac,w,g,Pcap=pc)); rec.update({f"{k}_P{pc}_{x}":v for x,v in m.items()})
    rows.append(rec)
json.dump(rows,open("refine.json","w"),indent=1)
