"""Summarise results/part2_runs.json -> results/part2_summary.json, results/RESULTS_TABLE.md and figures/part2_summary.png"""
import json, numpy as np, collections
rows = json.load(open("../results/part2_runs.json"))
METR = [("aloft", "flying %"), ("available", "flying+docked %"), ("docked_share", "docked %"), ("shore_link", "≥1 drone-gateway link %"), ("fleet_connected", "airborne drones with route %"),
        ("single_piece", "one-piece %"), ("open_sea_area_service", "open-sea area served %"), ("ge_256k", "users ≥256 kbps %"), ("median_user_kbps", "median user kbps"),
        ("dock_sessions_per_drone_year", "dock sessions/drone-yr"), ("ditch_events", "ditches/yr"), ("mass", "mass kg")]
def get(r, k):
    if k in r and r[k] is not None: return r[k]
    return None
def stat(vals): v = np.array([x for x in vals if x is not None], float); return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, int(len(v))) if len(v) else (None, None, 0)
S = collections.OrderedDict(); labels = {}
for r in rows:
    k = (r["key"], r["scenario"]); labels[r["key"]] = r["label"]; S.setdefault(k, []).append(r)
out = {}
for (key, scen), rs in S.items():
    d = {m: stat([get(r, m) for r in rs]) for m, _ in METR}
    d["line_cov"] = stat([r["border"]["line_cov_mean"] for r in rs]); d["AIS_obs"] = stat([r["border"]["AIS"]["observed"] for r in rs]); d["dark_obs"] = stat([r["border"]["dark"]["observed"] for r in rs])
    d["AIS_alert1h"] = stat([r["border"]["AIS"]["alert_within_1h"] for r in rs]); d["dark_alert1h"] = stat([r["border"]["dark"]["alert_within_1h"] for r in rs]); d["reports_delivered"] = stat([r["relay"]["delivered"] for r in rs])
    out["%s|%s" % (key, scen)] = d
json.dump(out, open("../results/part2_summary.json", "w"), indent=1)
def f(s, pct=True, nd=1):
    if s[0] is None: return "-"
    m, sd, n = s; sc = 100 if pct else 1; return ("%.*f ± %.*f" % (nd, m*sc, nd, sd*sc)) if n > 1 else ("%.*f" % (nd, m*sc))
L = ["| Config | Year | n | flying % | +docked % | drones with route % | one piece % | border line cov % | AIS seen % | dark seen % | AIS alert ≤1 h % | dark alert ≤1 h % | open-sea served % | median user kbps | ≥256 kbps % |", "|" + "---|"*15]
for key in labels:
    for scen in ("stress", "normal"):
        d = out.get("%s|%s" % (key, scen))
        if not d: continue
        L.append("| %s: %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (key, labels[key], scen, d["aloft"][2], f(d["aloft"]), f(d["available"]), f(d["fleet_connected"]), f(d["single_piece"]), f(d["line_cov"]), f(d["AIS_obs"]), f(d["dark_obs"]),
                 f(d["AIS_alert1h"]), f(d["dark_alert1h"]), f(d["open_sea_area_service"]), f(d["median_user_kbps"], False, 0), f(d["ge_256k"])))
open("../results/RESULTS_TABLE.md", "w").write("\n".join(L) + "\n\nmean ± sample std over seeds (n = seeds). stress = monsoon-stress year (cloud x0.7 Jun-Sep).\n"); print("\n".join(L))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    keys = [k for k in labels if "%s|stress" % k in out]; fig, ax = plt.subplots(1, 3, figsize=(16, 4.8)); x = np.arange(len(keys))
    for a, (m, t) in zip(ax, (("aloft", "Flying share"), ("fleet_connected", "Airborne drones with route to a gateway"), ("line_cov", "Border line within 25 km of a drone"))):
        for j, scen in enumerate(("stress", "normal")):
            v = [out["%s|%s" % (k, scen)][m] if "%s|%s" % (k, scen) in out else (None, 0, 0) for k in keys]
            a.bar(x + (j - 0.5)*0.38, [100*(s[0] or 0) for s in v], 0.38, yerr=[100*(s[1] or 0) for s in v], label=scen, capsize=2)
        a.set_xticks(x); a.set_xticklabels(keys); a.set_title(t); a.set_ylabel("%"); a.grid(axis="y", alpha=0.3)
    ax[0].legend(); plt.tight_layout(); plt.savefig("../figures/part2_summary.png", dpi=130); print("figure saved")
except Exception as e: print("figure skipped", e)
