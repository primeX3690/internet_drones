"""Multi-drone collision avoidance by altitude separation + closest-point-of-approach (CPA) checks.
Layering: station-keeping drones keep their assigned level; transiting drones (relief flights, docking runs) use separate transit levels by heading; an emergency/low-energy drone has priority.
The resolver only changes altitude (cheap and predictable for fixed-wing drones); horizontal speed commands are untouched."""
import numpy as np
def cpa(p1, v1, p2, v2, horizon=180.0):
    dp = p2 - p1; dv = v2 - v1; vv = float(np.dot(dv, dv)); t = 0.0 if vv < 1e-9 else float(np.clip(-np.dot(dp, dv)/vv, 0.0, horizon)); q = dp + dv*t; return t, float(np.hypot(q[0], q[1])), float(abs(q[2]))
class AltitudeBands:
    """Levels in metres: station layer = base + 30 m x (slot index mod 3) so that neighbouring slots differ; transit layers 120 m / 240 m above the highest station level for eastbound / westbound flight."""
    def __init__(self, base=100.0, step=30.0, transit_gap=120.0): self.base, self.step, self.gap = base, step, transit_gap
    def station_level(self, slot): return self.base + self.step*(slot % 3)
    def transit_level(self, heading_rad): top = self.base + 2*self.step; return top + (self.gap if np.cos(heading_rad) >= 0 else 2*self.gap)
class Deconflictor:
    def __init__(self, h_sep=800.0, v_sep=60.0, horizon=180.0, climb=2.0): self.h, self.v, self.hor, self.climb = h_sep, v_sep, horizon, climb
    def resolve(self, drones):
        """drones: list of dict(id, p(3, z up), v(3), prio). Returns {id: vertical speed command (m/s)} for drones that must change altitude (lower priority yields; ties: higher id)."""
        cmd = {}
        for i in range(len(drones)):
            for j in range(i + 1, len(drones)):
                a, b = drones[i], drones[j]; t, dh, dz = cpa(a["p"], a["v"], b["p"], b["v"], self.hor)
                if dh < self.h and dz < self.v:
                    yield_ = a if (a["prio"], -a["id"]) < (b["prio"], -b["id"]) else b; other = b if yield_ is a else a; sgn = 1.0 if yield_["p"][2] >= other["p"][2] else -1.0
                    cmd[yield_["id"]] = sgn*self.climb
        return cmd
def crossing_trial(rng, deconflict, n_chain=20, spacing=55e3, jitter=2500.0, n_transit=6, dt=5.0, T=7200.0):
    """Chain of station-keeping drones on a line with random level assignment; transit drones fly across the chain. Returns number of near misses (< 500 m horizontal and < 50 m vertical)."""
    bands = AltitudeBands(); dec = Deconflictor(); st = []; 
    for k in range(n_chain): st.append(dict(id=k, p=np.array([k*spacing, rng.normal(0, jitter), bands.station_level(k) if deconflict else 100.0 + rng.normal(0, 8.0)]), v=np.zeros(3), prio=1, kind="station"))
    tr = []
    for k in range(n_transit):
        x0 = rng.uniform(0, n_chain*spacing); head = rng.choice([0.0, np.pi]); y0 = -90e3*np.sign(np.cos(head) + 1e-9)*0 + rng.uniform(-60e3, 60e3); hdg = rng.choice([np.pi/2, -np.pi/2]); alt = (bands.transit_level(hdg + 0.0) if deconflict else 100.0 + rng.normal(0, 8.0))
        tr.append(dict(id=100 + k, p=np.array([x0, y0, alt]), v=np.array([0.0, 9.0*np.sign(np.sin(hdg)), 0.0]), prio=2, kind="transit"))
    D = st + tr; miss = 0; counted = set()
    for step in range(int(T/dt)):
        for d in D:
            if d["kind"] == "station": d["v"][:2] = rng.normal(0, 0.5, 2)
            d["p"] = d["p"] + d["v"]*dt
        if deconflict:
            cmd = dec.resolve(D)
            for d in D:
                if d["id"] in cmd: d["p"][2] += cmd[d["id"]]*dt
        for i in range(len(D)):
            for j in range(i + 1, len(D)):
                if D[i]["kind"] == "station" and D[j]["kind"] == "station": continue
                if abs(D[i]["p"][0] - D[j]["p"][0]) > 600 or abs(D[i]["p"][1] - D[j]["p"][1]) > 600: continue
                if np.hypot(*(D[i]["p"][:2] - D[j]["p"][:2])) < 500.0 and abs(D[i]["p"][2] - D[j]["p"][2]) < 50.0 and (D[i]["id"], D[j]["id"]) not in counted: counted.add((D[i]["id"], D[j]["id"])); miss += 1
    return miss
