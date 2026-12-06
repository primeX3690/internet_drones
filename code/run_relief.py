"""Make-before-break relief handoff study (from the pitch notes). 12 m airframe, licensed v2 radio, docking + standoff.
R0 docking only | R1 +6 standby drones at island docks, relief handoff | R2 +6 standby, 5 floating docks on the border line | R3 +10 standby, 5 floating docks.
python run_relief.py [stress|normal]  -> ../results/relief_runs.json (resumable). slot_occupancy = share of the 38 station slots with a flying drone within 25 km."""
import json, os, sys, time
from theater import *
BASE = dict(v2=True, eirp_cap=False, dock=True, coast_mode="standoff", dag=False)
CFG = [("R0", "docking only (no standby)", {}), ("R1", "+6 standby at island docks, relief", dict(n_standby=6, relief=True)),
       ("R2", "+6 standby, 5 floating docks, relief", dict(n_standby=6, relief=True, float_docks=5)), ("R3", "+10 standby, 5 floating docks, relief", dict(n_standby=10, relief=True, float_docks=5))]
if __name__ == "__main__":
    scen = sys.argv[1] if len(sys.argv) > 1 else "stress"; seed = 600 if scen == "stress" else 602; out = "../results/relief_runs.json"
    rows = json.load(open(out)) if os.path.exists(out) else []; done = {(r["key"], r["scenario"]) for r in rows}; ac = make_ac(12, 18, 14, "eoir"); t0 = time.time()
    for key, label, kw in CFG:
        if (key, scen) in done: continue
        r = run_year(ac, seed, scen == "stress", **BASE, **kw); keep = {k: r[k] for k in ("n_slots", "n_standby", "slot_occupancy", "relief_handoffs", "aloft", "available", "docked_share", "fleet_connected", "single_piece", "dock_sessions_per_drone_year")}
        rows.append(dict(key=key, label=label, scenario=scen, seed=seed, line_cov=r["border"]["line_cov_mean"], dark_seen=r["border"]["dark"]["observed"], AIS_seen=r["border"]["AIS"]["observed"], **keep))
        json.dump(rows, open(out, "w"), indent=1, default=float); print(key, scen, {k: round(float(v), 3) for k, v in keep.items()}, "line %.3f" % r["border"]["line_cov_mean"], round(time.time() - t0), "s", flush=True)
