import json, sys, time
import numpy as np
from theater import *
ac = airframe(12, 18, 14); ALL = ("Agatti", "Kavaratti", "Minicoy", "Androth", "Kalpeni")
CFG = [("F1 barrier + 5 island gateways + R2 patch", dict(layout="barrier", gw_names=ALL, radio="R2"), (600, 601, 602)),
       ("F2 barrier + 5 island gateways + R1 omni", dict(layout="barrier", gw_names=ALL, radio="R1"), (600, 602)),
       ("F3 barrier + single gateway (Agatti) + R2", dict(layout="barrier", gw_names=("Agatti",), radio="R2"), (600, 602)),
       ("F4 area grid + 5 island gateways + R2", dict(layout="grid", gw_names=ALL, radio="R2"), (600, 602)),
       ("F5 barrier + R2, no anchors, slow return 3 m/s", dict(layout="barrier", gw_names=ALL, radio="R2", anchors=False, gmax=3.0), (600, 602)),
       ("F6 dense barrier 35 km + 5 gateways + R2", dict(layout="barrier", gw_names=ALL, radio="R2", barrier_spacing=35e3), (600, 602)),
       ("F7 barrier + monsoon upwind offset 40 km + R2", dict(layout="barrier", gw_names=ALL, radio="R2", barrier_bias=40e3), (600, 602))]
rows = []; t0 = time.time()
for nm, kw, seeds in CFG:
    for sd in seeds:
        r = run_year(ac, sd, sd != 602, **kw); r.update(name=nm, seed=sd, scenario=("base" if sd == 602 else "stress")); rows.append(r)
        json.dump(rows, open("theater_final.json", "w"), indent=1, default=float)
        print(nm, sd, {k: (round(float(v), 3)) for k, v in r.items() if isinstance(v, (int, float, np.floating)) and k in ("aloft", "shore_link", "open_sea_area_service", "ge_64k")}, r["border"]["line_cov_mean"], round(time.time()-t0), "s", flush=True)
