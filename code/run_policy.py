"""Handover-trigger and solar-aware energy policies (12 m airframe, licensed radio, docking + 6 standby + 5 floating docks = config R2 of run_relief.py).
soc = fixed state-of-charge triggers (dock below 20 %, relief below 55 %, eco below 30 %) | pnr = point-of-no-return margin triggers | solar = dynamic eco reserve from the solar forecast.
python run_policy.py [stress|normal]  -> ../results/policy_runs.json (resumable)"""
import json, os, sys, time
from theater import *
BASE = dict(v2=True, eirp_cap=False, dock=True, coast_mode="standoff", dag=False, n_standby=6, relief=True, float_docks=5)
CFG = [("soc", {}), ("soc+solar", dict(solar_aware=True)), ("pnr", dict(dock_policy="pnr")), ("pnr+solar", dict(dock_policy="pnr", solar_aware=True))]
if __name__ == "__main__":
    scen = sys.argv[1] if len(sys.argv) > 1 else "stress"; seed = 600 if scen == "stress" else 602; out = "../results/policy_runs.json"
    rows = json.load(open(out)) if os.path.exists(out) else []; done = {(r["key"], r["scenario"]) for r in rows}; ac = make_ac(12, 18, 14, "eoir"); t0 = time.time()
    for key, kw in CFG:
        if (key, scen) in done: continue
        r = run_year(ac, seed, scen == "stress", **BASE, **kw)
        rows.append(dict(key=key, scenario=scen, seed=seed, line_cov=r["border"]["line_cov_mean"], dark_seen=r["border"]["dark"]["observed"], **{k: r[k] for k in ("slot_occupancy", "aloft", "available", "docked_share", "fleet_connected", "single_piece", "relief_handoffs", "dock_sessions_per_drone_year")}))
        json.dump(rows, open(out, "w"), indent=1, default=float); print(key, scen, {k: round(float(v), 3) for k, v in rows[-1].items() if isinstance(v, float)}, round(time.time() - t0), "s", flush=True)
