"""Run the final recommended configuration on REAL ERA5 data.
Usage: python run_real.py era5_9.5N_74E.csv [span AR batt_kg]     (default 12 18 14)
Final config: 5 anchor drones near gateway (500 W cap, standard battery), 1 relay buoy 35 km offshore, 8 m/s return, coast pin."""
import sys, json
from swarm_cov3 import *; from real_forcing import n_years
csvp = sys.argv[1]; sp, AR_, B_ = (float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (12.0, 18.0, 14.0)
ac = airframe(sp, AR_, B_); rows = []
for y in range(n_years(csvp)):
    r = run_year(ac, 0, False, real_csv=csvp, real_year=y, anchors_n=5, anchor_batt_x=1.0, gmax=8.0, coast_mode="pin"); r["year"] = y; rows.append(r)
    print(y, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    json.dump(rows, open("real_data_results.json", "w"), indent=1)
import numpy as np
print("MEAN over", len(rows), "years: aloft %.3f  shore link %.3f  50 km coverage %.3f  worst-year aloft %.3f" % (np.mean([r["aloft"] for r in rows]), np.mean([r["shore_link"] for r in rows]), np.mean([r["cov_AIS/ELINT 50km"] for r in rows]), min(r["aloft"] for r in rows)))
