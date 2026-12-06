"""What does it take to give users 256 kbps / 1 Mbps? Short monsoon-window sensitivity runs (1000 h from day 154) of the final layout; each row changes the radio.
python speed_study.py -> ../results/speed_study.json"""
import json, time
from theater import *
rows = []; ac = make_ac(12, 18, 14); base = dict(v2=True, eirp_cap=False, dock=True, coast_mode="standoff", hours=1000, h0=3700, dag=False)
CASES = [("omni user 5 dBi, demand 256 kbps (licensed)", dict(demand=256e3)), ("omni user, demand 1 Mbps", dict(demand=1e6)), ("ship panel antenna 12 dBi, demand 1 Mbps", dict(demand=1e6, user_gain=12.0)),
         ("ship panel 12 dBi + licence-exempt EIRP cap, 1 Mbps", dict(demand=1e6, user_gain=12.0, eirp_cap=True)), ("omni user, licence-exempt EIRP cap, 256 kbps", dict(demand=256e3, eirp_cap=True))]
for nm, kw in CASES:
    t = time.time(); r = run_year(ac, 600, True, **{**base, **kw}); rows.append(dict(case=nm, **{k: r[k] for k in ("users_in_access", "ge_64k", "ge_256k", "ge_1M", "median_user_kbps", "mean_link_kbps", "fleet_connected", "access_radius_km")}))
    print(nm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != "case"}, round(time.time() - t), "s", flush=True); json.dump(rows, open("../results/speed_study.json", "w"), indent=1)
