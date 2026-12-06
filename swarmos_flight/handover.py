"""Mid-air area and target handover (make before break) between drones, driven by the PNR trigger.
Protocol over a lossy bus: REQUEST_RELIEF -> OFFER (bid) -> ACCEPT -> replacement flies to the area -> STATE_TRANSFER (area + track table) -> TRANSFER_ACK -> HANDOFF_COMPLETE -> old drone released.
The old drone keeps its area and tracks until the ACK arrives and the replacement is on station; if the transfer fails it keeps them and asks again (no gap, no duplicate track IDs)."""
import numpy as np
class TrackTable:
    """Global track IDs are created by the first observer and never change on handover; owner changes."""
    def __init__(self): self.t = {}; self.n = 0
    def update(self, owner, pos, vel, cls, now):
        for tid, tr in self.t.items():
            if np.linalg.norm(tr["pos"] + tr["vel"]*(now - tr["t"]) - pos) < 600.0: tr.update(pos=pos, vel=vel, cls=cls, t=now, owner=owner); return tid
        self.n += 1; self.t[self.n] = dict(pos=np.array(pos, float), vel=np.array(vel, float), cls=cls, t=now, owner=owner); return self.n
    def snapshot(self): return {k: dict(v) for k, v in self.t.items()}
class HandoverNode:
    def __init__(self, nid, role, pos, energy_wh, bus, area_xy=None): self.id, self.role, self.p, self.E, self.bus, self.area = nid, role, np.array(pos, float), energy_wh, bus, area_xy; self.tracks = TrackTable() if role == "owner" else None
    state = "IDLE"; partner = None; t_req = -1e9; replacement_ready = False; log = None
def handover_scenario(loss=0.3, relief_fails=False, seed=0, dt=1.0, T=12000.0):
    """Owner drone holds an area and tracks two ships; PNR logic calls relief; a standby 25 km away replaces it. Returns metrics."""
    from swarm_coord import SimNetwork
    from pnr_calculator import point_of_no_return, relief_trigger
    rng = np.random.default_rng(seed); net = SimNetwork(rng, latency=0.2, drop=loss); A = HandoverNode(0, "owner", (0, 0), 420.0, net, area_xy=(0.0, 0.0)); B = HandoverNode(1, "standby", (25e3, 0.0), 4500.0, net)
    P = lambda v: 110.0; ships = [np.array([3000.0, 2000.0]), np.array([-4000.0, 1500.0])]; sv = [np.array([-4.0, 1.0]), np.array([3.0, 0.5])]; t = 0.0; events = []; gap_s = 0.0; ids_seen = {}; id_changes = 0; released = None; req_sent = False; acked = False
    B.p = np.array([25e3, 0.0]); B_flying = False; reply_pending = []
    while t < T:
        for k in range(2): ships[k] = ships[k] + sv[k]*dt
        if A.role == "owner":
            A.E -= 125.0*dt/3600.0                                                                   # holding power
            for k in range(2):
                tid = A.tracks.update(0, ships[k].copy(), sv[k], "cargo", t); ids_seen.setdefault(k, set()).add(tid)
        if B.role == "owner":
            for k in range(2):
                tid = B.tracks.update(1, ships[k].copy(), sv[k], "cargo", t); ids_seen.setdefault(k, set()).add(tid)
        if A.role == "owner" and not req_sent or (A.role == "owner" and req_sent and not acked and t - A.t_req > 120.0 and not B_flying):
            pn = point_of_no_return(A.E, 150.0, A.p, (0, 0), (30e3, 0.0), (0.0, 0.0), P, 9.0, 21.0, 125.0)
            trig, eta = relief_trigger(pn["time_to_pnr_s"], np.linalg.norm(B.p - A.p), 9.0, buffer_s=900.0)
            if trig: A.t_req = t; req_sent = True; net.send(0, 1, dict(t="REQ", area=A.area), t); events.append((round(t), "REQUEST_RELIEF (time to PNR %.0f s, relief ETA %.0f s)" % (pn["time_to_pnr_s"], eta)))
        for (tt, to, frm, m) in net.deliver(t):
            if to == 1 and m["t"] == "REQ" and not B_flying and not relief_fails: net.send(1, 0, dict(t="OFFER", bid=B.E), t)
            if to == 0 and m["t"] == "OFFER": net.send(0, 1, dict(t="ACCEPT"), t)
            if to == 1 and m["t"] == "ACCEPT": B_flying = True; events.append((round(t), "replacement launched"))
            if to == 1 and m["t"] == "STATE": B.tracks = TrackTable(); B.tracks.t = {k: dict(v, owner=1) for k, v in m["tracks"].items()}; B.tracks.n = max(m["tracks"]) if m["tracks"] else 0; B.role = "owner"; net.send(1, 0, dict(t="ACK"), t); events.append((round(t), "state received, B owns area+tracks"))
            if to == 0 and m["t"] == "ACK" and not acked: acked = True; net.send(0, 1, dict(t="DONE"), t)
        if B_flying and B.role != "owner":
            d = A.p - B.p; r = np.linalg.norm(d)
            if r > 800.0: B.p = B.p + d/r*9.0*dt
            elif t - getattr(B, "t_state", -1e9) > 5.0: B.t_state = t; net.send(0, 1, dict(t="STATE", tracks=A.tracks.snapshot()), t) if False else net.send(0, 1, dict(t="STATE", tracks=A.tracks.snapshot()), t)
        if B.role == "owner" and A.role == "owner" and int(t) % 5 == 0: net.send(1, 0, dict(t="ACK"), t)                    # ACK is repeated until the old drone has seen it
        if A.role == "owner" and A.E <= 150.0: A.role = "forced_home"; events.append((round(t), "old drone reached its energy reserve without relief: leaves the area"))
        if acked and A.role == "owner" and B.role == "owner" and released is None: A.role = "released"; released = t; events.append((round(t), "HANDOFF_COMPLETE, old drone released"))
        if A.role != "owner" and B.role != "owner": gap_s += dt
        if B.role == "owner" and t - (released or t) > 600: break
        t += dt
    for k, s in ids_seen.items(): id_changes += len(s) - 1
    return dict(loss=loss, relief_fails=relief_fails, handoff_done=released is not None, released_at_s=released, gap_s=gap_s, track_id_changes=id_changes, old_drone_energy_wh_at_release=round(A.E, 1), events=events)
