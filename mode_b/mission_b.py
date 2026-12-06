"""Mode B mission simulation: inspectors patrol sectors of the pipeline corridor at 30-80 m AGL with a TDLAS laser; a leak triggers slow-down + camera inspection and an alert that must reach
the control room through cellular towers or, inside the coverage gap, through a relay drone. The role manager switches drones between INSPECTOR / RELAY / STANDBY by contract-net bids and
does make-before-break takeovers when an inspector's battery is low. python mission_b.py  (runs the demo scenario and prints metrics)"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import theater as T
from mode_b import corridor as C, tdlas as TD
GAP = (55e3, 95e3); R_LINK = 60e3; RELAY_Z = 400.0; V_CRUISE = 14.0; V_INSPECT = 9.0; LOW_SOC = 0.25; DEPOT_S = 45e3
S_ROUTE, XY, ZT = C.build_route(100.0); ALT, AGL_PROF, STATS = C.terrain_following(S_ROUTE, ZT); TOW = C.towers(S_ROUTE[-1], GAP); L_ROUTE = S_ROUTE[-1]
def pos_at(s): s = np.clip(s, 0, L_ROUTE); return np.array([np.interp(s, S_ROUTE, XY[:, 0]), np.interp(s, S_ROUTE, XY[:, 1])])
def tangent_at(s): a = pos_at(s + 50.0); b = pos_at(s - 50.0); d = a - b; return d/max(np.linalg.norm(d), 1e-9)
def alt_at(s): return float(np.interp(np.clip(s, 0, L_ROUTE), S_ROUTE, ALT))
def ter_at(s): return float(np.interp(np.clip(s, 0, L_ROUTE), S_ROUTE, ZT))
TOW_XY = np.array([pos_at(s) + 1000.0*np.array([-tangent_at(s)[1], tangent_at(s)[0]]) for s in TOW])
AC = T.make_ac(12, 18, 14, "eoir"); V_, P_, VMP, VC = T.tables(AC, 300.0); CAP = AC.batt_wh; PAYLOAD_W = 25.0                                   # TDLAS 15 W + camera 10 W
pw = lambda v: float(np.interp(v, V_, P_)) + AC.hotel_w + PAYLOAD_W
def r_cell(agl): return 5000.0 + 7000.0*float(np.clip((agl - 100.0)/200.0, 0, 1))
class Drone:
    def __init__(self, i, role, s, soc, sector=None, dirn=1, seed=0):
        self.id, self.role, self.s, self.E, self.sector, self.dir = i, role, float(s), soc*CAP, sector, dirn; self.state = "PATROL"; self.z = alt_at(s) if role == "INSPECTOR" else ter_at(s); self.target = s; self.takeover_of = None; self.cool = -1.0
        self.laser = TD.TdlasLaser(thr=30.0, seed=seed); self.det = TD.Detector(); self.timer = 0.0; self.alerts = []; self.conn = False; self.home_sector = sector; self.stat = dict(det=[], false_trig=0)
    @property
    def agl(self): return self.z - ter_at(self.s)
def connectivity(drones):
    act = [d for d in drones if d.role in ("INSPECTOR", "RELAY", "STANDBY")]; xyz = {d.id: np.r_[pos_at(d.s), d.agl] for d in act}; conn = {d.id: False for d in act}
    for d in act:
        p = xyz[d.id][:2]; dist = np.linalg.norm(TOW_XY - p, axis=1).min() if len(TOW_XY) else 1e9; conn[d.id] = dist <= r_cell(d.agl)
    ch = True
    while ch:
        ch = False
        for a in act:
            if conn[a.id]: continue
            for b in act:
                if conn[b.id] and np.linalg.norm(xyz[a.id] - xyz[b.id]) <= min(T.hz(max(a.agl, 1.0), max(b.agl, 1.0)), R_LINK): conn[a.id] = True; ch = True; break
    for d in act: d.conn = conn[d.id]
def run_mission(hours=3.0, leak_s=62e3, leak_t=600.0, leak_rate=0.02, seed=1, relay_enabled=True, soc2=0.28, with_leak=True, interferent_rate=0.4, verbose=False):
    rng = np.random.default_rng(seed); dt = 1.0; N = int(hours*3600); ev = []; leaks = [TD.Leak(pos_at(leak_s) + np.array([8.0, 0.0]), leak_rate, leak_t)] if with_leak else []
    drones = [Drone(0, "INSPECTOR", 25e3, 0.9, (0, 50e3), 1, seed + 1), Drone(1, "INSPECTOR", 52e3, soc2, (50e3, 100e3), 1, seed + 2), Drone(2, "INSPECTOR", 102e3, 0.9, (100e3, L_ROUTE), 1, seed + 3), Drone(3, "STANDBY", DEPOT_S, 0.95, seed=seed + 4), Drone(4, "STANDBY", DEPOT_S, 0.95, seed=seed + 5)]
    for d in drones: d.laser.ip = interferent_rate
    M = dict(t_detect=None, t_alert=None, t_delivered=None, false_alerts=0, role_switches=[], max_disc_in_gap=0.0, gap_conn_s=0.0, gap_s=0.0, presence_loss={0: 0.0, 1: 0.0, 2: 0.0}, takeovers=[], relay_assigned_t=None, leak_alerts=0, sector_uncovered_s=0.0)
    wdir = 0.0; disc = 0.0; delivered = []; alerts_all = []
    for k in range(N):
        t = k*dt; wdir = 0.97*wdir + rng.normal(0, 0.05); wspd = 5.0 + 1.0*np.sin(t/900.0)
        for d in drones:
            if d.role == "INSPECTOR":
                if d.takeover_of is not None:                                                         # flying to relieve a low-battery inspector (make before break)
                    old = drones[d.takeover_of]; v = V_CRUISE; d.s += np.sign(old.s - d.s)*v*dt
                    if abs(old.s - d.s) < 500.0: old.role = "RTB"; d.sector, d.dir = old.sector, old.dir; d.home_sector = old.sector; d.takeover_of = None; d.state = "PATROL"; M["takeovers"].append((t, old.id, d.id))
                elif d.state == "PATROL":
                    v = V_CRUISE; d.s += d.dir*v*dt
                    if d.s >= d.sector[1]: d.dir = -1; d.s = d.sector[1]
                    if d.s <= d.sector[0]: d.dir = 1; d.s = d.sector[0]
                else: v = V_INSPECT; d.timer -= dt
                zt = alt_at(d.s); dz = zt - d.z; d.z = zt; d.E -= (pw(v) + (AC.mass*9.81*max(dz, 0)/0.55/3600.0*3600.0/dt if False else 0.0))*dt/3600.0 + AC.mass*9.81*max(dz, 0)/0.55/3600.0
                nl = [lk for lk in leaks if np.linalg.norm(pos_at(d.s) - lk.xy) < 400.0]
                x = d.laser.sample(t, pos_at(d.s), max(d.agl, 5.0), tangent_at(d.s), nl, wspd, wdir, active_leaks=bool(nl))
                if d.state == "PATROL" and t > d.cool and d.det.update(t, x): d.state = "INSPECT"; d.timer = 40.0; d.det.fires = []; d.t_trig = t; d.near_leak = any(np.linalg.norm(pos_at(d.s) - lk.xy) < 150.0 and t >= lk.t0 for lk in leaks)
                if d.state == "INSPECT" and d.timer <= 0:
                    real = d.near_leak; confirm = (rng.random() < 0.95) if real else (rng.random() > 0.8)                                  # camera step: 95 % TP, rejects 80 % of interferents
                    if confirm: a = dict(t_gen=t, drone=d.id, delivered=None, real=real, s=d.s); d.alerts.append(a); alerts_all.append(a)
                    if real and M["t_detect"] is None: M["t_detect"] = d.t_trig - leak_t
                    if not real: M["false_trig"] = M.get("false_trig", 0) + 1; M["false_alerts"] += int(confirm)
                    d.state = "PATROL"; d.cool = t + 120.0; d.det.fires = []
            elif d.role == "RELAY":
                d.s += np.sign(d.target - d.s)*min(V_CRUISE*dt, abs(d.target - d.s)); d.z = ter_at(d.s) + RELAY_Z; d.E -= pw(VMP if abs(d.target - d.s) < 1.0 else V_CRUISE)*dt/3600.0
            elif d.role == "RTB":
                d.s += np.sign(DEPOT_S - d.s)*min(V_CRUISE*dt, abs(DEPOT_S - d.s)); d.z = ter_at(d.s) + 40.0; d.E -= pw(V_CRUISE)*dt/3600.0
                if abs(d.s - DEPOT_S) < 1.0: d.role = "STANDBY" if d.E > 0.5*CAP else "CHARGING"
            elif d.role == "CHARGING":
                d.E = min(d.E + 150.0*dt/3600.0, CAP); d.role = "STANDBY" if d.E >= 0.85*CAP else "CHARGING"
            d.E = max(d.E, 0.0)
        connectivity(drones)
        for d in drones:                                                                              # alert delivery: store and forward until a path to a tower exists
            for a in d.alerts:
                if a["delivered"] is None and d.conn: a["delivered"] = t + 2.0
        ins = [d for d in drones if d.role == "INSPECTOR" and d.takeover_of is None]
        for d in ins:                                                                                 # connectivity of inspectors inside / near the gap
            if GAP[0] - 3e3 <= d.s <= GAP[1] + 3e3:
                M["gap_s"] += dt; M["gap_conn_s"] += dt*d.conn; disc = 0.0 if d.conn else disc + dt; M["max_disc_in_gap"] = max(M["max_disc_in_gap"], disc)
        for sid in (0, 1, 2):
            if not any(d.role in ("INSPECTOR", "RTB") and d.sector == (d.home_sector if False else [(0, 50e3), (50e3, 100e3), (100e3, L_ROUTE)][sid]) and d.role == "INSPECTOR" for d in drones): M["presence_loss"][sid] += dt
        # ---------------- role manager (contract net), every 5 s
        if k % 5 == 0:
            relays = [d for d in drones if d.role == "RELAY"]; s_T = TOW[TOW < GAP[0]].max(); need_s = [d.s for d in ins if GAP[0] - 8e3 <= d.s <= GAP[1] + 3e3]
            n_need = 0
            if relay_enabled and need_s: n_need = 1 + (int(np.ceil(max(0.0, (max(need_s) - (s_T + 8e3 + 55e3))/50e3))) if max(need_s) > s_T + 63e3 else 0)
            targets = [s_T + 8e3 + 50e3*i for i in range(n_need)]
            while len(relays) < n_need:
                cands = [d for d in drones if d.role == "STANDBY" and d.E > 0.5*CAP]; src = "STANDBY"
                if not cands: cands = [d for d in ins if d.takeover_of is None and (d.sector[1] < GAP[0] - 8e3 or d.sector[0] > GAP[1] + 3e3) and d.E > 0.5*CAP]; src = "INSPECTOR"
                if not cands: break
                tgt_i = targets[len(relays)]; bid = lambda d: d.E/CAP - abs(d.s - tgt_i)/200e3; w = max(cands, key=bid)
                w.role = "RELAY"; w.target = tgt_i; relays.append(w); M["role_switches"].append((t, w.id, src + "->RELAY")); M["relay_assigned_t"] = M["relay_assigned_t"] if M["relay_assigned_t"] is not None else t
            if n_need == 0 and relays and t - M.get("last_need", -1e9) > 600.0:
                for r in relays:
                    sec = r.home_sector
                    if sec is not None: r.role = "INSPECTOR"; r.state = "PATROL"; M["role_switches"].append((t, r.id, "RELAY->INSPECTOR"))
                    else: r.role = "RTB"; M["role_switches"].append((t, r.id, "RELAY->STANDBY"))
            if n_need: M["last_need"] = t
            if n_need and len(relays) >= 1:
                for i, r in enumerate(sorted(relays, key=lambda d: d.target)): pass
            for d in ins:                                                                             # low battery -> standby takes over
                if d.E < LOW_SOC*CAP and not any(o.takeover_of == d.id for o in drones) and d.role == "INSPECTOR":
                    cands = [o for o in drones if o.role == "STANDBY" and o.E > 0.7*CAP]
                    if cands: w = min(cands, key=lambda o: abs(o.s - d.s)); w.role = "INSPECTOR"; w.takeover_of = d.id; w.sector = d.sector; w.state = "PATROL"; w.z = alt_at(w.s); M["role_switches"].append((t, w.id, "STANDBY->INSPECTOR(takeover of %d)" % d.id))
                    else: M["sector_uncovered_s"] += 5.0
    A = [a for a in alerts_all if a["real"]]; M["leak_alerts"] = len(A); M["t_alert"] = (min(a["t_gen"] for a in A) - leak_t) if A else None
    dl = [a["delivered"] - a["t_gen"] for a in A if a["delivered"] is not None]; M["alert_latency_s"] = float(np.median(dl)) if dl else None; M["alert_delivered"] = bool(dl)
    M["gap_conn_frac"] = M["gap_conn_s"]/max(M["gap_s"], 1.0); M["energy_left_soc"] = {d.id: round(d.E/CAP, 3) for d in drones}; M["agl_stats"] = STATS; M["role_switches"] = [(round(a, 0), b, c) for a, b, c in M["role_switches"]]; M["takeovers"] = [(round(a, 0), b, c) for a, b, c in M["takeovers"]]
    return M
def false_alarm_rate(hours=20.0, interferent_rate=0.4, seed=3):
    """Leak-free patrol: number of alerts the control room would get per 100 flight hours (laser spikes + interferents, after detector persistence and the camera step)."""
    rng = np.random.default_rng(seed); laser = TD.TdlasLaser(seed=seed, interferent_rate_per_h=interferent_rate); det = TD.Detector(); trig = 0; alerts = 0; cool = -1.0; N = int(hours*3600)
    for k in range(N):
        t = float(k); x = laser.sample(t, np.zeros(2), 50.0, np.array([0.0, 1.0]), [], 5.0, 0.0, active_leaks=False)
        if t > cool and det.update(t, x): trig += 1; cool = t + 120.0; det.fires = []; alerts += int(rng.random() > 0.8)
    return dict(hours=hours, triggers=trig, false_alerts=alerts, false_alerts_per_100h=100.0*alerts/hours, triggers_per_100h=100.0*trig/hours)
if __name__ == "__main__":
    r = run_mission(); print(json.dumps({k: v for k, v in r.items() if k not in ("agl_stats",)}, indent=1, default=float)[:2500])
