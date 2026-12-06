"""Sensitivity: C3 configuration with the component-build-up CD0 (0.0178 for 12 m) instead of the assumed 0.013, and with real-looking (ERA5-like) forcing.
python run_sens.py -> ../results/sens_runs.json"""
import json
from theater import *
from dataclasses import replace
out = []
ac0 = make_ac(12, 18, 14, "eoir"); ac1 = replace(ac0, CD0=0.0178); kw = dict(v2=True, eirp_cap=False, dock=True, coast_mode="standoff", dag=False)
for nm, ac, extra, sd, st in (("C3 CD0=0.013 (assumed)", ac0, {}, 600, True), ("C3 CD0=0.0178 (build-up)", ac1, {}, 600, True), ("C3 CD0=0.0178 (build-up)", ac1, {}, 602, False),
                              ("C3 on ERA5-like file (synthetic climatology, year 2)", ac0, dict(era5="../data/generated/era5_like_9.5N_72E.csv", era5_year=2), 600, False)):
    r = run_year(ac, sd, st, **kw, **extra); out.append(dict(case=nm, seed=sd, stress=st, **{k: r[k] for k in ("aloft", "available", "docked_share", "fleet_connected", "single_piece", "dock_sessions_per_drone_year", "ditch_events")}, line_cov=r["border"]["line_cov_mean"]))
    print(out[-1], flush=True); json.dump(out, open("../results/sens_runs.json", "w"), indent=1, default=float)
