"""High-altitude relay layer study under heavy monsoon (window 1500 h from day 154, stress year). Resumable: python run_altitude.py [more]"""
import json, os, sys, time
import altitude_layer as AL, theater as T
ac = T.make_ac(12, 18, 14, "eoir"); OUT = "../results/altitude_runs.json"
def rk(z, cap=150.0): return min(cap, 0.7*AL.link_range_km(z, z, 256)[0])
CFG = [("A_100m_60km", dict(layout="A", policy="fixed", z_fixed=100, relay_km=60)), ("A_fixed1000", dict(layout="A", policy="fixed", z_fixed=1000, relay_km=rk(1000))),
       ("A_fixed2000", dict(layout="A", policy="fixed", z_fixed=2000, relay_km=rk(2000))), ("A_fixed3000", dict(layout="A", policy="fixed", z_fixed=3000, relay_km=rk(3000))),
       ("A_auto_drop", dict(layout="A", policy="auto", relay_km=rk(3000))), ("B_100m_60km", dict(layout="B", policy="fixed", z_fixed=100, relay_km=60, n_standby=8)),
       ("B_auto_drop", dict(layout="B", policy="auto", relay_km=rk(3000), n_standby=8)), ("A_auto_powerlaw_wind", dict(layout="A", policy="auto", relay_km=rk(3000), profile="powerlaw")),
       ("A_auto_jet_x1.5", dict(layout="A", policy="auto", relay_km=rk(3000), jet_scale=1.5))]
if __name__ == "__main__":
    rows = json.load(open(OUT)) if os.path.exists(OUT) else []; done = {(r["key"], r["seed"]) for r in rows}; t0 = time.time()
    for key, kw in CFG:
        for sd in (600, 601):
            if (key, sd) in done: continue
            r = AL.run_layer(ac, seed=sd, **kw); r.update(key=key, seed=sd); rows.append(r); json.dump(rows, open(OUT, "w"), indent=1, default=float)
            print(key, sd, "fleet %d relay %d | fly %.3f avail %.3f occ %.3f route %.3f line %.3f alt %.0f m forced-desc/yr %.0f" % (r["fleet"], r["n_relay"], r["flying"], r["available"], r["slot_occupancy"], r["route_share"], r["line_cov"], r["relay_mean_alt_m"] or 0, r["forced_descents_per_year"]), round(time.time() - t0), "s", flush=True)
            if time.time() - t0 > 240: sys.exit(0)
