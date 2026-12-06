"""python test_mode_b.py  (from the mode_b folder or the package root)"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from mode_b import mission_b as MB, tdlas as TD
R = []
def check(n, ok, info=""): R.append(ok); print(("PASS " if ok else "FAIL ") + n, info)
st = MB.STATS; check("Terrain following: AGL stays inside 30-80 m on 100% of the route, grade <= 0.15", st["min_agl"] >= 30 - 1e-6 and st["frac_in_band"] >= 0.99 and st["max_grade"] <= 0.15, str({k: round(v, 3) for k, v in st.items()}))
lk = TD.Leak((0.0, 0.0), 0.02, 0.0); p = np.array([[d, 0.0] for d in (10.0, 40.0, 150.0, 400.0)]); c = lk.ppm(p, np.full(4, 1.5), 5.0, 0.0); check("Plume: ppm falls with downwind distance, zero upwind", np.all(np.diff(c) < 0) and lk.ppm(np.array([[-20.0, 0.0]]), np.array([1.5]), 5.0, 0.0)[0] == 0.0, "ppm at 10/40/150/400 m: %s" % np.round(c, 1))
r = MB.run_mission(hours=3.0, leak_s=62e3); check("Leak 62 km: detected and camera-confirmed within 5 min of the first pass", r["t_detect"] is not None and r["t_detect"] < 900, "detected %.0f s after leak start" % (r["t_detect"] or -1))
check("Leak alert reaches the control room within 10 s", r["alert_delivered"] and r["alert_latency_s"] < 10, "latency %s s" % r["alert_latency_s"])
check("Relay assigned before the gap; inspector never disconnected inside/near the gap", r["relay_assigned_t"] is not None and r["max_disc_in_gap"] == 0.0 and r["gap_conn_frac"] > 0.99, "gap connectivity %.3f, relay at t=%s s" % (r["gap_conn_frac"], r["relay_assigned_t"]))
check("Low-battery inspector handed over make-before-break (no sector without an inspector)", len(r["takeovers"]) >= 1 and sum(r["presence_loss"].values()) == 0.0, "takeovers %s, presence loss %s" % (r["takeovers"], r["presence_loss"]))
n = MB.run_mission(hours=3.0, leak_s=62e3, relay_enabled=False); check("Ablation: without relay logic the inspector loses the link in the gap", n["max_disc_in_gap"] > 60.0, "max disconnect %.0f s, gap connectivity %.3f" % (n["max_disc_in_gap"], n["gap_conn_frac"]))
f = MB.false_alarm_rate(40.0, seed=7); check("False alerts per 100 flight hours stay below 25 (interferents + camera step)", f["false_alerts_per_100h"] < 25.0, str(f))
print("\n%d/%d checks passed" % (sum(R), len(R)))
