import json, time, numpy as np
from theater import *
ac = airframe(12, 18, 14); ALL = ("Agatti", "Kavaratti", "Minicoy", "Androth", "Kalpeni")
CFG = [("F6 dense barrier 35 km + 5 gateways + R2", dict(layout="barrier", gw_names=ALL, radio="R2", barrier_spacing=35e3), (600, 602)),
       ("F7 barrier + monsoon upwind offset 40 km + R2", dict(layout="barrier", gw_names=ALL, radio="R2", barrier_bias=40e3), (600, 602)),
       ("F8 dense barrier 35 km + upwind offset 40 km + R2", dict(layout="barrier", gw_names=ALL, radio="R2", barrier_spacing=35e3, barrier_bias=40e3), (600, 602))]
rows = []; t0 = time.time()
for nm, kw, seeds in CFG:
    for sd in seeds:
        r = run_year(ac, sd, sd != 602, **kw); r.update(name=nm, seed=sd, scenario=("base" if sd == 602 else "stress")); rows.append(r)
        json.dump(rows, open("theater_results2.json", "w"), indent=1, default=float)
        print(nm, sd, r["n_drones"], round(r["aloft"], 3), round(r["shore_link"], 3), round(r["border"]["line_cov_mean"], 3), round(time.time()-t0), "s", flush=True)
