"""Part-1/Part-2 experiment batch (resumable). Each configuration is run for several seeds in the monsoon-stress year and the normal year.
python run_part2.py [out.json]   (about 75 s per simulated year on one core; the full batch is about 1 hour)"""
import json, os, sys, time, numpy as np
from theater import *
STRESS = (600, 601, 603); NORMAL = (602, 604, 605)
V2 = dict(v2=True); LIC = dict(v2=True, eirp_cap=False); DK = dict(dock=True, coast_mode="standoff")
CFG = [  # key, label, airframe(span, AR, batt, payload, sector_antenna), kwargs, n_seeds_per_scenario
 ("C0", "P1 package model (legacy radio, 12 m, EO/IR, coast pin)", (12, 18, 14, "eoir", False), dict(), 3),
 ("C2", "v2 radio+MAC+sensors, licensed 2.4 GHz, 12 m, pin", (12, 18, 14, "eoir", True), LIC, 3),
 ("C3", "C2 + island docking + coast standoff", (12, 18, 14, "eoir", True), {**LIC, **DK}, 3),
 ("C4", "C3 with 15 m / 26 kg airframe", (15, 18, 26, "eoir", True), {**LIC, **DK}, 3),
 ("C1", "v2 radio, licence-exempt EIRP cap 36 dBm, 12 m, pin", (12, 18, 14, "eoir", True), V2, 2),
 ("C3s", "C2 + coast ditching (planned ditch + boat recovery, no dock)", (12, 18, 14, "eoir", True), {**LIC, "coast_mode": "ditch"}, 1),
 ("C5", "C3 with 15 m + maritime radar (duty-cycled, +8 kg, +48 W)", (15, 18, 26, "radar_maritime", True), {**LIC, **DK, "payload": "radar_maritime"}, 2),
 ("C7", "C3 with 14 m / 22 kg airframe", (14, 18, 22, "eoir", True), {**LIC, **DK}, 1),
 ("C6", "C3 with 13 m / 18 kg airframe", (13, 18, 18, "eoir", True), {**LIC, **DK}, 1),
 ("C8", "C3 with radar-lite payload (12 m)", (12, 18, 14, "radar_lite", True), {**LIC, **DK, "payload": "radar_lite"}, 1)]
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "../results/part2_runs.json"; rows = json.load(open(out)) if os.path.exists(out) else []; done = {(r["key"], r["seed"]) for r in rows}; t0 = time.time()
    for key, label, af, kw, ns in CFG:
        for scen, seeds in (("stress", STRESS[:ns]), ("normal", NORMAL[:ns])):
            for sd in seeds:
                if (key, sd) in done: continue
                sp, AR, B, pl, sa = af; ac = make_ac(sp, AR, B, pl, sector_antenna=sa)
                r = run_year(ac, sd, scen == "stress", dag=(key in ("C0", "C3") and sd == 600), **kw); r.update(key=key, label=label, seed=sd, scenario=scen, airframe=dict(span=sp, AR=AR, batt_kg=B, payload=pl))
                rows.append(r); json.dump(rows, open(out, "w"), indent=1, default=float)
                print(key, scen, sd, "aloft %.3f avail %.3f conn %.3f piece %.3f line %.3f" % (r["aloft"], r["available"], r["fleet_connected"], r["single_piece"], r["border"]["line_cov_mean"]), round(time.time() - t0), "s", flush=True)
