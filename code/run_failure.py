"""Self-healing test: kill k barrier drones for 48 h and compare the mean share of airborne drones with a route to a gateway against an identical control run (hours 200-248 of a 300 h window).
The sim step is 1 hour: this shows how much connectivity a relay loss costs, NOT the 3-5 s protocol reaction claimed in the notes (needs a packet-level simulator). python run_failure.py"""
import json, numpy as np
from theater import *
ac = make_ac(12, 18, 14, "eoir"); base = dict(v2=True, eirp_cap=False, dock=True, coast_mode="standoff", dag=False, hours=300, h0=2000, series=True); out = []
ctl = run_year(ac, 602, False, **base)["conn_series"]
for k, idx in ((2, [10, 11]), (4, [9, 10, 11, 12])):
    inj = run_year(ac, 602, False, inject_fail=[(2200, idx, 48)], **base)["conn_series"]
    out.append(dict(killed=k, mean_route_share_control=float(np.mean(ctl[200:248])), mean_route_share_killed=float(np.mean(inj[200:248])), hourly_flip_hours_control=int(sum(abs(ctl[i] - ctl[i - 1]) > 0.5 for i in range(201, 248))))); print(out[-1])
json.dump(out, open("../results/failure_test.json", "w"), indent=1)
