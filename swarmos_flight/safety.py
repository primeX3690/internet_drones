"""Safety & recovery: dynamic geofence, moving-ship deck landing with heave/pitch/roll compensation, and a store-and-forward data-mule mode."""
import math
from typing import TypedDict
import numpy as np


def _finite_vector(name, value, size):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError("{} must be a finite vector of shape ({},)".format(name, size))
    return result


# ------------------------------------------------------------------ geofence
class Geofence:
    """Polygon (local x,y) + altitude band + time-limited no-fly circles that can be added at run time (civil aircraft, storm cell). check() returns an action and a velocity that keeps the vehicle inside/outside."""
    def __init__(self, poly, alt_min=5.0, alt_max=500.0, margin=60.0, lookahead=8.0):
        self.poly = np.asarray(poly, dtype=float)
        if self.poly.ndim != 2 or self.poly.shape[1] != 2 or len(self.poly) < 3 or not np.all(np.isfinite(self.poly)):
            raise ValueError("poly must contain at least three finite 2D vertices")
        if len(np.unique(self.poly, axis=0)) < 3:
            raise ValueError("poly must contain at least three distinct vertices")
        x, y = self.poly[:, 0], self.poly[:, 1]
        area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        if area <= 1e-8:
            raise ValueError("poly must enclose a non-zero area")
        if not (math.isfinite(alt_min) and math.isfinite(alt_max) and alt_min < alt_max):
            raise ValueError("altitude limits must be finite and ordered")
        if not (math.isfinite(margin) and margin >= 0 and math.isfinite(lookahead) and lookahead > 0):
            raise ValueError("margin must be non-negative and lookahead positive")
        self.amin, self.amax, self.margin, self.look = alt_min, alt_max, margin, lookahead
        self.zones = []
    def add_zone(self, center, radius, t0, t1):
        center = _finite_vector("center", center, 2)
        if not (math.isfinite(radius) and radius > 0 and math.isfinite(t0) and math.isfinite(t1) and t0 <= t1):
            raise ValueError("zone radius and time interval must be valid")
        self.zones.append((center, float(radius), float(t0), float(t1)))
    def inside(self, p):
        q = np.asarray(p, dtype=float)
        if q.ndim != 1 or q.size < 2 or not np.all(np.isfinite(q)):
            raise ValueError("point must contain at least two finite coordinates")
        q = q[:2]
        x, y = q; P = self.poly; c = False
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            ab = b - a
            denom = float(np.dot(ab, ab))
            if denom <= 1e-16:
                if np.linalg.norm(q - a) <= 1e-8:
                    return True
                continue
            frac = float(np.clip(np.dot(q - a, ab) / denom, 0.0, 1.0))
            if np.linalg.norm(q - (a + frac * ab)) <= 1e-8:
                return True
            if (a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
                c = not c
        return c
    def dist_edge(self, p):
        P = self.poly; best = float("inf"); q = np.asarray(p, dtype=float); nn = None
        if q.ndim != 1 or q.size < 2 or not np.all(np.isfinite(q)):
            raise ValueError("point must contain at least two finite coordinates")
        q = q[:2]
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            ab = b - a
            denom = float(np.dot(ab, ab))
            if denom <= 1e-16:
                continue
            t = np.clip(np.dot(q - a, ab) / denom, 0.0, 1.0)
            c = a + t * ab
            d = float(np.linalg.norm(q - c))
            if d < best:
                best, nn = d, c
        if nn is None:
            raise ValueError("polygon has no non-degenerate edges")
        return float(best), nn
    def check(self, pos, vel, now, alt):
        pos = _finite_vector("pos", pos, 3)
        v = _finite_vector("vel", vel, 3).copy()
        if not (math.isfinite(now) and math.isfinite(alt)):
            raise ValueError("now and altitude must be finite")
        action = "OK"
        fut = pos[:2] + v[:2] * self.look
        if not self.inside(pos[:2]):
            d, c = self.dist_edge(pos[:2])
            dirn = (c - pos[:2]) / max(d, 1e-6)
            v[:2] = dirn * max(3.0, np.linalg.norm(v[:2]))
            return "BREACH_RETURN", v
        if not self.inside(fut) or self.dist_edge(pos[:2])[0] < self.margin:
            d, c = self.dist_edge(pos[:2])
            n = pos[:2] - c
            n = n / max(np.linalg.norm(n), 1e-6)
            vn = np.dot(v[:2], -n)
            if vn > 0:
                v[:2] = v[:2] + n * vn + n * 0.5
                action = "SOFT_FENCE"
        for (c, r, t0, t1) in self.zones:
            if not (t0 <= now <= t1): continue
            rel = pos[:2] - c; d = np.linalg.norm(rel)
            if d < r + self.margin:
                n = rel / d if d > 1e-6 else np.array([1.0, 0.0])
                tangent = np.array([-n[1], n[0]])
                v[:2] = n * max(4.0, np.linalg.norm(v[:2]) * 0.5) + tangent * np.sign(np.dot(vel[:2], tangent) + 1e-9) * 3.0
                action = "NFZ_AVOID" if d >= r else "NFZ_ESCAPE"
        if alt > self.amax: v[2] = max(v[2], 1.5); action = "ALT_HIGH"
        elif alt < self.amin: v[2] = min(v[2], -1.5); action = "ALT_LOW"
        return action, v
# ------------------------------------------------------------------ ship deck landing
class ShipMotion:
    """Ship moving in a straight line with heave/pitch/roll of sea state 3-5. deck point lever arms (lx aft, ly starboard) convert angles to vertical motion. Up is positive in *_up quantities."""
    def __init__(self, p0=(0.0, 0.0), speed=7.0, heading_deg=0.0, heave=0.7, pitch_deg=2.0, roll_deg=4.0, T=(7.0, 6.5, 9.0), lever=(-14.0, 2.0), H0=8.0, seed=1):
        self.p0 = _finite_vector("p0", p0, 2)
        periods = _finite_vector("T", T, 3)
        lever = _finite_vector("lever", lever, 2)
        values = (speed, heading_deg, heave, pitch_deg, roll_deg, H0)
        if not all(math.isfinite(value) for value in values) or speed < 0 or heave < 0 or H0 < 0:
            raise ValueError("ship motion parameters must be finite and physically non-negative")
        if np.any(periods <= 0):
            raise ValueError("ship motion periods must be positive")
        rng = np.random.default_rng(seed); h = np.radians(heading_deg); self.vel = speed*np.array([np.cos(h), np.sin(h)]); self.A = (heave, np.radians(pitch_deg), np.radians(roll_deg)); self.T = periods; self.ph = rng.uniform(0, 6.28, 3); self.lx, self.ly = lever; self.H0 = H0
    def pos(self, t): return self.p0 + self.vel*t
    def deck_up(self, t): w = [2*np.pi/x for x in self.T]; return self.H0 + self.A[0]*np.sin(w[0]*t + self.ph[0]) + self.lx*np.sin(self.A[1]*np.sin(w[1]*t + self.ph[1])) + self.ly*np.sin(self.A[2]*np.sin(w[2]*t + self.ph[2]))
    def deck_vz(self, t, e=1e-3): return (self.deck_up(t + e) - self.deck_up(t - e))/(2*e)
    def tilt_deg(self, t): w = [2*np.pi/x for x in self.T]; return np.degrees(max(abs(self.A[1]*np.sin(w[1]*t + self.ph[1])), abs(self.A[2]*np.sin(w[2]*t + self.ph[2]))))
class DeckPredictor:
    """Ridge least-squares fit of the measured deck height on a bank of sinusoids (periods 4-14 s) over the last window; predicts height and vertical speed seconds ahead."""
    def __init__(self, window=30.0, periods=np.arange(4.0, 14.01, 0.5), lam=0.05):
        periods = np.asarray(periods, dtype=float)
        if not np.isfinite(window) or window <= 0 or periods.ndim != 1 or len(periods) == 0 or np.any(~np.isfinite(periods)) or np.any(periods <= 0):
            raise ValueError("window and sinusoid periods must be finite and positive")
        if not np.isfinite(lam) or lam < 0:
            raise ValueError("ridge regularization must be finite and non-negative")
        self.w = float(window); self.om = 2*np.pi/periods; self.lam = float(lam); self.t: list[float] = []; self.z: list[float] = []; self.coef = None; self.mean = 0.0
    def add(self, t, z):
        if not np.isfinite(t) or not np.isfinite(z):
            raise ValueError("deck measurements must be finite")
        if self.t and t <= self.t[-1]:
            raise ValueError("deck sample times must be strictly increasing")
        self.t.append(float(t)); self.z.append(float(z))
    def _basis(self, t): t = np.atleast_1d(t)[:, None]; return np.hstack([np.ones_like(t), np.sin(self.om*t), np.cos(self.om*t)])
    def fit(self, now):
        keep = [i for i, t in enumerate(self.t) if t >= now - self.w]; self.t = [self.t[i] for i in keep]; self.z = [self.z[i] for i in keep]
        if len(self.t) < max(60, self._basis(np.array([now])).shape[1] + 1): self.coef = None; return False
        A = self._basis(np.asarray(self.t, dtype=float))
        measurements = np.asarray(self.z, dtype=float)
        self.mean = float(np.mean(measurements))
        y = measurements - self.mean
        regularizer = self.lam * np.eye(A.shape[1])
        regularizer[0, 0] = 1e-6
        self.coef = np.linalg.solve(A.T @ A + regularizer, A.T @ y)
        return bool(np.all(np.isfinite(self.coef)))
    def height(self, t):
        return self.mean + float((self._basis(t) @ self.coef)[0]) if self.coef is not None else None
    def vz(self, t, e=0.02):
        if self.coef is None:
            return 0.0
        upper = self.height(t + e)
        lower = self.height(t - e)
        if upper is None or lower is None:
            return 0.0
        return (upper - lower) / (2.0 * e)
class DeckLander:
    """TRACK -> DESCEND -> COMMIT -> LANDED, with WAVEOFF. Horizontal: ship-velocity feed-forward + PD. Vertical: follows predicted deck height; commits only in a quiet window
    (predicted deck vertical speed and tilt below limits for the whole remaining descent) and then descends at a fixed closing speed relative to the deck."""
    def __init__(self, clearance0=7.0, v_close=1.2, hz_ok=1.0, vz_quiet=0.55, tilt_max=4.5, vmax=14.0):
        values = (clearance0, v_close, hz_ok, vz_quiet, tilt_max, vmax)
        if not all(np.isfinite(value) and value > 0 for value in values):
            raise ValueError("deck landing limits must be finite and positive")
        self.s = "TRACK"; self.c = clearance0; self.c0 = clearance0; self.vc = v_close; self.hz_ok = hz_ok; self.vq = vz_quiet; self.tm = tilt_max; self.vmax = vmax; self.stable_s = 0.0; self.t_commit: float | None = None; self.log = []
    def step(self, dt, now, pos_ned, vel_ned, ship_p, ship_v, pred, tilt_fn):
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(now):
            raise ValueError("deck control time step and time must be finite and valid")
        pos_ned = _finite_vector("pos_ned", pos_ned, 3)
        vel_ned = _finite_vector("vel_ned", vel_ned, 3)
        ship_p = _finite_vector("ship_p", ship_p, 2)
        ship_v = _finite_vector("ship_v", ship_v, 2)
        e = ship_p - pos_ned[:2]; err = np.linalg.norm(e); up = -pos_ned[2]; v_cmd_h = ship_v + 0.9*e + 0.25*(ship_v - vel_ned[:2])*0; sp = np.linalg.norm(v_cmd_h); v_cmd_h = v_cmd_h if sp < self.vmax else v_cmd_h/sp*self.vmax
        zd = pred.height(now + 0.3); vzd = pred.vz(now + 0.3)
        if zd is None: return v_cmd_h, 0.0, self.s
        if self.s == "TRACK":
            self.stable_s = self.stable_s + dt if err < 1.5 else 0.0
            if self.stable_s > 3.0: self.s = "DESCEND"
            vz_up = 1.0*(zd + self.c - up) + vzd
        elif self.s == "DESCEND":
            self.c = max(self.c - 0.8*dt, 1.5); vz_up = 1.5*(zd + self.c - up) + vzd
            if err > 3.0: self.s = "TRACK"; self.stable_s = 0.0; self.c = self.c0
            if self.c <= 1.55 and err < self.hz_ok:
                T = (up - zd)/self.vc + 0.4; ts = np.arange(0, max(T, 0.5), 0.1) + now + 0.3
                if max(abs(pred.vz(t)) for t in ts) < self.vq and max(tilt_fn(t) for t in ts) < self.tm: self.s = "COMMIT"; self.t_commit = now
        elif self.s == "COMMIT":
            vz_up = vzd - self.vc - 0.8*max(0.0, (up - zd) - 3.0)
            if self.t_commit is None or err > 2.0 or now - self.t_commit > 8.0: self.s = "WAVEOFF"
        elif self.s == "WAVEOFF":
            vz_up = 2.0; self.c = self.c0
            if up > zd + self.c0 - 1.0: self.s = "TRACK"; self.stable_s = 0.0
        else: vz_up = 0.0
        return v_cmd_h, -vz_up, self.s
# ------------------------------------------------------------------ data mule
class _BufferedMessage(TypedDict):
    t: float
    size: float
    prio: float
    ttl: float
    payload: object


class StoreForward:
    """Priority queue with capacity and TTL. Transfers happen at link_rate bytes/s while a link exists."""
    def __init__(self, cap_bytes=50_000_000):
        if not np.isfinite(cap_bytes) or cap_bytes <= 0:
            raise ValueError("buffer capacity must be finite and positive")
        self.cap = float(cap_bytes); self.q: list[_BufferedMessage] = []; self.used = 0.0; self.dropped = 0; self.sent = 0; self.latency = []
    def put(self, now, size, prio=1, ttl=3600.0, payload=None):
        if not all(np.isfinite(value) for value in (now, size, prio, ttl)) or now < 0 or size <= 0 or ttl <= 0:
            raise ValueError("message time, size, priority and TTL must be finite and valid")
        if size > self.cap:
            raise ValueError("message size exceeds the entire buffer capacity")
        message: _BufferedMessage = {
            "t": float(now), "size": float(size), "prio": float(prio),
            "ttl": float(ttl), "payload": payload,
        }
        self.q.append(message); self.used += message["size"]
        while self.used > self.cap and self.q:
            self.q.sort(key=lambda item: (item["prio"], item["t"]))
            dropped = self.q.pop(0); self.used -= dropped["size"]; self.dropped += 1
        return any(item is message for item in self.q)
    def drain(self, now, dt, rate):
        if not all(np.isfinite(value) for value in (now, dt, rate)) or now < 0 or dt < 0 or rate < 0:
            raise ValueError("drain time, duration and rate must be finite and non-negative")
        previous_count = len(self.q)
        self.q = [m for m in self.q if now - m["t"] < m["ttl"]]
        if len(self.q) != previous_count:
            self.used = float(sum(message["size"] for message in self.q))
        budget = rate*dt
        self.q.sort(key=lambda m: (-m["prio"], m["t"]))
        while self.q and budget > 0:
            m = self.q[0]
            if m["size"] <= budget: budget -= m["size"]; self.q.pop(0); self.used -= m["size"]; self.sent += 1; self.latency.append(now - m["t"])
            else: m["size"] -= budget; self.used -= budget; budget = 0
class MuleController:
    """COLLECT (stay on task, buffer data) -> TRANSIT (fly to the base/peer when the link has been down for `out_s` and the buffer is worth carrying) -> DELIVER -> RETURN to the task position."""
    def __init__(self, link_range=15000.0, out_s=120.0, min_bytes=2_000_000, speed=18.0): self.R, self.out_s, self.min, self.speed = link_range, out_s, min_bytes, speed; self.s = "COLLECT"; self.t_out = 0.0
    def step(self, dt, pos, task_pos, base_pos, buf):
        in_range = np.linalg.norm(pos[:2] - base_pos[:2]) < self.R; self.t_out = 0.0 if in_range else self.t_out + dt
        if self.s == "COLLECT" and not in_range and self.t_out > self.out_s and buf.used >= self.min: self.s = "TRANSIT"
        if self.s == "TRANSIT" and in_range: self.s = "DELIVER"
        if self.s == "DELIVER" and buf.used <= 0: self.s = "RETURN"
        if self.s == "RETURN" and np.linalg.norm(pos[:2] - task_pos[:2]) < 300.0: self.s = "COLLECT"
        tgt = {"COLLECT": task_pos, "TRANSIT": base_pos, "DELIVER": pos, "RETURN": task_pos}[self.s]; d = tgt[:2] - pos[:2]; n = np.linalg.norm(d)
        return (d/n*min(self.speed, n*0.2) if n > 1.0 else np.zeros(2)), self.s, in_range
