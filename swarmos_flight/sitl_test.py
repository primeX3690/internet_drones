"""Test scenarios for the SwarmOS flight layer. Default: MockVehicle (no PX4 needed). `--sitl udp://:14540` drives a real PX4 SITL vehicle for the GPS-dropout scenario
(inject the failure in the PX4 shell: `failure gps off` / `failure gps ok`, needs SYS_FAILURE_EN=1). Usage: python sitl_test.py [all|gps|leader|deck|mule|fence] [--sitl URL]"""
import sys, numpy as np
from px4_interface import MockVehicle
from nav_fallback import NavManager
from swarm_coord import boids_step, RaftNode, SimNetwork, run_raft, PheromoneGrid, StigmergyAllocator
from safety import Geofence, ShipMotion, DeckPredictor, DeckLander, StoreForward, MuleController
from edge_ai import EdgeAIHook, StubClassifier
import handover as HO, deconflict as DC
from pnr_calculator import point_of_no_return, relief_trigger, return_energy_wh
RES = []
def check(name, ok, info=""): RES.append(ok); print(("PASS " if ok else "FAIL ") + name, info)
def test_gps_dropout(sitl=None):
    dt = 0.05
    if sitl:
        from px4_interface import Px4MavsdkVehicle; uav = Px4MavsdkVehicle(sitl); T = 240.0; jam = (None, None)
        print("SITL: inject `failure gps off` at ~40 s and `failure gps ok` at ~160 s in the PX4 shell")
    else: uav = MockVehicle("u0", seed=3); T = 240.0; jam = (40.0, 160.0)
    nav = NavManager(); wps = [np.array(p, float) for p in ((400, 0), (400, 400), (0, 400), (0, 0))]; k = 0; t = 0.0; maxerr = 0.0; ratio = 0.0; t_sw = None; steps = []; last = None; maxjump = 0.0; uav.set_velocity_ned(0, 0, 0)
    while t < T:
        if not sitl: uav.gps_blocked = jam[0] <= t < jam[1]
        g = uav.gps()
        sensors = uav.sensor_snapshot()
        est, vel, st, sig, act = nav.update(
            dt,
            g,
            sensors.get("optical_flow_velocity_ne_mps"),
            sensors.get("barometer_altitude_m"),
            imu_accel_ned=sensors.get("imu_accel_ned_mps2"),
            mag_heading_rad=sensors.get("mag_heading_rad"),
            airspeed_mps=sensors.get("airspeed_mps"),
            wind_ned=sensors.get("wind_ne_mps"),
        )
        d = wps[k] - est[:2]
        if np.linalg.norm(d) < 20: k = (k + 1) % 4
        v = d/np.linalg.norm(d)*8.0; uav.set_velocity_ned(v[0], v[1], 0.0); uav.advance(dt); t += dt
        if not sitl:
            err = np.linalg.norm(est[:2] - uav.position_truth()[:2]); (maxerr := max(maxerr, err)) if jam[0] <= t < jam[1] else None; ratio = max(ratio, err/sig) if jam[0] + 5 <= t < jam[1] else ratio
            if last is not None: maxjump = max(maxjump, np.linalg.norm(est - last)/dt - 8.5 if jam[1] <= t < jam[1] + 12 else 0.0)
            last = est.copy()
            if t_sw is None and st == "VIO": t_sw = t
        elif int(t/dt) % 200 == 0: print("t=%.0f state=%s sigma=%.1f" % (t, st, sig))
    if sitl: print("events:", nav.events); return
    final = np.linalg.norm(est[:2] - uav.position_truth()[:2])
    check("GPS dropout: switch to VIO within 0.5 s of loss", t_sw is not None and t_sw - jam[0] < 0.5, "t_switch=%.2f s (jam at %.0f)" % (t_sw or -1, jam[0]))
    check("GPS dropout: true error stays inside the filter's own 3-sigma bound during the 120 s outage", ratio < 3.0, "max error %.1f m; worst error/sigma %.2f (sigma at 120 s = %.1f m)" % (maxerr, ratio, np.sqrt(1 + (nav.k_bias*120**1.5)**2)))
    check("GPS dropout: smooth re-acquisition (position correction slower than 5 m/s, no jump)", nav.max_corr < 5.0, "peak correction speed %.2f m/s; events %s" % (nav.max_corr, nav.events[:6]))
    check("GPS dropout: back on GPS and error small", nav.state == "GPS" and final < 3.0, "final error %.2f m" % final)
def test_leader_failure():
    rng = np.random.default_rng(5); ids = list(range(5)); net = SimNetwork(rng); nodes = {i: RaftNode(i, ids, net, rng) for i in ids}; dt = 0.02; t = 0.0; first = None
    uavs = {i: MockVehicle("u%d" % i, pos=(rng.uniform(-60, 60), rng.uniform(-60, 60), -50), seed=i) for i in ids}; minsep = 1e9; kill_t = 10.0; new_t = None; old = None; two = 0
    while t < 30.0:
        run_raft(nodes, net, t, dt)
        L = [n for n in nodes.values() if n.state == "leader" and n.id not in net.down]
        if len({n.term for n in L}) < len(L): two += 1                                 # two leaders in the same term = split brain
        if first is None and L: first = t; nodes[L[0].id].propose("roles", {"relay": [0, 1], "inspect": [2, 3, 4]}); old = L[0].id
        if t >= kill_t and old is not None and old not in net.down: net.down.add(old); uavs[old].alive = False
        if t > kill_t and new_t is None and old in net.down and any(n.state == "leader" and n.id != old for n in nodes.values()): new_t = t
        if t >= 20.0 and old in net.down: net.down.discard(old); uavs[old].alive = True
        if int(t/dt) % 5 == 0:
            for i, u in uavs.items():
                if not u.alive: u.sp[:] = 0; continue
                me = dict(pos=u.p, vel=u.v); nb = [dict(pos=o.p, vel=o.v) for j, o in uavs.items() if j != i and o.alive]; v = boids_step(me, nb, goal=np.array([250.0, 80.0, -50.0])); u.set_velocity_ned(*v)
        for u in uavs.values(): u.advance(dt)
        al = [u.p for u in uavs.values() if u.alive]; minsep = min(minsep, min(np.linalg.norm(a - b) for i, a in enumerate(al) for b in al[i + 1:]))
        t += dt
    final_leaders = [n for n in nodes.values() if n.state == "leader"]; dist = np.mean([np.linalg.norm(u.p[:2] - np.array([250.0, 80.0])) for u in uavs.values() if u.alive])
    check("Raft: initial leader elected", first is not None and first < 2.0, "elected at %.2f s" % (first or -1))
    check("Raft: new leader within 2.5 s of leader loss", new_t is not None and new_t - kill_t < 2.5, "failover %.2f s" % ((new_t or 99) - kill_t))
    check("Raft: no split brain; replicated roles survive", two == 0 and all(n.data.get("roles") for n in nodes.values() if n.id != old or True), "same-term double leaders: %d" % two)
    check("Raft: old leader rejoins as follower", old is not None and nodes[old].state == "follower" and len(final_leaders) == 1, "leaders now: %s" % [n.id for n in final_leaders])
    check("Boids: no collisions (min separation > 5 m) and swarm advances to goal", minsep > 5.0 and dist < 150.0, "min sep %.1f m, mean distance to goal %.0f m" % (minsep, dist))
    g = PheromoneGrid(8, 8, 500.0); al = StigmergyAllocator(g, np.random.default_rng(1)); g.add_task((6, 6), 1.0); picks = []
    for k in range(40):
        c = al.choose(np.array([200.0, 200.0]), taken=picks[-2:]); picks.append(c); g.deposit_visit(g.center(c)); g.step(10.0)
    check("Stigmergy: tasked cell is visited, coverage spreads (>=15 distinct cells in 40 picks)", (6, 6) in picks and len(set(picks)) >= 15, "distinct %d" % len(set(picks)))
def test_deck_landing():
    dt = 0.05; ship = ShipMotion(p0=(0, 0), speed=7.0, heading_deg=0.0, seed=2); rng = np.random.default_rng(4); uav = MockVehicle("u", pos=(-60.0, 8.0, -ship.H0 - 22.0), seed=9, tau=0.4, gust=0.08)
    pred = DeckPredictor(); lander = DeckLander(); t = 0.0; touch = None; log = []
    while t < 150.0 and touch is None:
        if int(round(t/dt)) % 2 == 0: pred.add(t, ship.deck_up(t) + rng.normal(0, 0.05))
        if int(round(t/dt)) % 10 == 0: pred.fit(t)
        vh, vd, st = lander.step(dt, t, uav.p, uav.v, ship.pos(t) + rng.normal(0, 0.1, 2), ship.vel, pred, ship.tilt_deg) if pred.coef is not None or t > 30 else (ship.vel*0, 0.0, "WARMUP")
        if st == "WARMUP":                                                                                                # approach at constant altitude while the deck model converges
            e = ship.pos(t) - uav.p[:2]; vh = ship.vel + 0.5*e; vd = 0.3*(uav.p[2] + ship.H0 + 22.0)
        uav.set_velocity_ned(vh[0], vh[1], vd); uav.advance(dt)
        up = -uav.p[2]; dk = ship.deck_up(t)
        if lander.s == "COMMIT" and up - dk <= 0.08: touch = (t, np.linalg.norm(ship.pos(t) - uav.p[:2]), (-uav.v[2]) - ship.deck_vz(t))
        t += dt
    ok = touch is not None
    check("Deck landing: touchdown achieved on moving, heaving deck", ok, "t=%.0f s, states reached %s" % (t, lander.s))
    if ok: check("Deck landing: horizontal error < 1.5 m and relative vertical speed < 1.5 m/s", touch[1] < 1.5 and abs(touch[2]) < 1.5, "horizontal %.2f m, relative vertical %.2f m/s (deck tilt at contact %.1f deg)" % (touch[1], touch[2], ship.tilt_deg(touch[0])))
def test_mule():
    dt = 1.0; buf = StoreForward(cap_bytes=400_000_000); mule = MuleController(link_range=15000.0, out_s=120.0, min_bytes=20_000_000); pos = np.array([60000.0, 0.0, -300.0]); task = pos.copy(); base = np.zeros(3); t = 0.0; made = 0; trips = 0; prev = "COLLECT"
    while t < 6 * 3600:
        if mule.s == "COLLECT" or mule.s == "TRANSIT" or mule.s == "RETURN":
            if t % 1 == 0 and t < 4*3600: buf.put(t, 64_000, prio=1 if int(t) % 60 else 3, ttl=7200.0); made += 64_000
        v, st, inr = mule.step(dt, pos, task, base, buf); pos[:2] += v*dt
        if inr: buf.drain(t, dt, 2_000_000)
        if st != prev and st == "TRANSIT": trips += 1
        prev = st; t += dt
    got = buf.sent/max(1, buf.sent + len(buf.q) + buf.dropped)
    check("Data mule: >90% of stored messages delivered, buffer not overflowing", got > 0.9 and buf.dropped == 0, "delivered %.1f%%, trips %d, median latency %.0f s" % (100*got, trips, float(np.median(buf.latency)) if buf.latency else -1))
def test_fence():
    gf = Geofence([(0, 0), (2000, 0), (2000, 2000), (0, 2000)], margin=80.0); gf.add_zone((1000.0, 1000.0), 250.0, 20.0, 400.0); uav = MockVehicle("u", pos=(200.0, 1000.0, -50.0), seed=2); t = 0.0; dt = 0.1; hit = False; out = False; acts = set()
    while t < 200.0:
        v = np.array([10.0, 0.0, 0.0]); a, v = gf.check(uav.p, v, t, -uav.p[2]); acts.add(a); uav.set_velocity_ned(*v); uav.advance(dt); t += dt
        if np.linalg.norm(uav.p[:2] - np.array([1000.0, 1000.0])) < 250.0 and t > 20.0: hit = True
        if not gf.inside(uav.p): out = True
    check("Geofence: dynamic NFZ avoided and polygon never left", (not hit) and (not out), "actions seen %s" % sorted(acts))
    h = EdgeAIHook(StubClassifier()); d = h.infer(None, dict(length_m=45.0)); check("Edge-AI hook returns detections within budget", len(d) == 1 and d[0].cls == "fishing" and h.miss == 0, str(d[0]))
def test_handover_pnr():
    P = lambda v: 110.0; calm = return_energy_wh((0, 0), (30e3, 0), (0.0, 0.0), P, 9.0, 21.0); head = return_energy_wh((0, 0), (30e3, 0), (-6.0, 0.0), P, 9.0, 21.0); lost = return_energy_wh((0, 0), (30e3, 0), (-10.0, 0.0), P, 9.0, 21.0)
    check("PNR: return energy grows with headwind and is infinite when the wind wins", calm < head and lost == float("inf"), "calm %.0f Wh, 6 m/s headwind %.0f Wh" % (calm, head))
    r = point_of_no_return(3000.0, 500.0, (0, 0), (-2.0, 0.0), (300e3, 0.0), (8.0, 0.0), P, 10.0, 21.0, 140.0); check("PNR: outbound drone gets a finite time/position to turn back", 0 < r["time_to_pnr_s"] < 48*3600 and r["pnr_pos"][0] < 0, "turn back in %.1f h at x=%.0f km" % (r["time_to_pnr_s"]/3600, r["pnr_pos"][0]/1e3))
    changing_wind = lambda pos, t: np.array([4.0 + min(t / 3600.0, 4.0), 0.0])
    dynamic = return_energy_wh((0, 0), (30e3, 0), (0.0, 0.0), P, 9.0, 21.0, wind_model=changing_wind, segment_m=5000.0)
    check("PNR: return-energy integration samples the route wind field", dynamic < calm and np.isfinite(dynamic), "constant-wind %.1f Wh, forecast %.1f Wh" % (calm, dynamic))
    solar_case = point_of_no_return(3000.0, 500.0, (0, 0), (-2.0, 0.0), (300e3, 0.0), (8.0, 0.0), P, 10.0, 21.0, 140.0, solar_w=lambda t: 50.0)
    check("PNR: solar availability delays the calculated turn-back time", solar_case["time_to_pnr_s"] > r["time_to_pnr_s"], "no-solar %.1f h, solar %.1f h" % (r["time_to_pnr_s"]/3600, solar_case["time_to_pnr_s"]/3600))
    for kw in (dict(loss=0.0), dict(loss=0.6, seed=2)):
        h = HO.handover_scenario(**kw); check("Handover (make-before-break) with %d%% message loss: done, no gap, no track-ID change" % (100*kw["loss"]), h["handoff_done"] and h["gap_s"] == 0 and h["track_id_changes"] == 0, "released at %.0f s, old drone kept %.0f Wh" % (h["released_at_s"], h["old_drone_energy_wh_at_release"]))
    h = HO.handover_scenario(loss=0.0, relief_fails=True); check("Handover: if no relief answers, the old drone holds until its reserve (gap is reported, not hidden)", (not h["handoff_done"]) and h["gap_s"] > 0, "gap %.0f s" % h["gap_s"])
def test_deconflict():
    rng = np.random.default_rng(3); a = sum(DC.crossing_trial(rng, False, T=3600.0) for _ in range(6)); rng = np.random.default_rng(3); b = sum(DC.crossing_trial(rng, True, T=3600.0) for _ in range(6))
    check("Deconfliction: altitude bands + CPA resolver remove near misses of crossing transit drones", b == 0 and a >= b, "near misses (<500 m, <50 m): same altitude %d, banded %d over 6 trials" % (a, b))
    d = DC.Deconflictor(); cmd = d.resolve([dict(id=1, p=np.array([0.0, 0.0, 100.0]), v=np.array([9.0, 0, 0]), prio=1), dict(id=2, p=np.array([3000.0, 20.0, 110.0]), v=np.array([-9.0, 0, 0]), prio=2)])
    check("CPA resolver: head-on pair at the same level -> lower-priority drone yields vertically", list(cmd) == [1], str(cmd))


def test_navigation_fusion_and_sensor_failures():
    nav = NavManager()
    gps = dict(fix=3, sats=12, hdop=0.8, pos=np.array([0.0, 0.0, -50.0]))
    result = None
    for _ in range(100):
        result = nav.update(
            0.05, gps, np.array([12.0, 0.0]), 50.0,
            imu_accel_ned=np.zeros(3), mag_heading_rad=0.0, airspeed_mps=10.0,
        )
    check(
        "EKF: optical-flow velocity and heading/airspeed identify horizontal wind",
        abs(nav.wind_ned[0] - 2.0) < 1.0 and abs(nav.wind_ned[1]) < 1.0,
        "estimated wind N/E %.2f/%.2f m/s" % tuple(nav.wind_ned),
    )
    gps_failed = dict(fix=0, sats=0, hdop=99.0, pos=None)
    for _ in range(20):
        result = nav.update(
            0.05, gps_failed, None, 50.0, imu_accel_ned=np.zeros(3),
            mag_heading_rad=0.0,
        )
    check(
        "EKF: GPS and optical-flow loss retain finite barometer/IMU state and raise uncertainty",
        result[2] == "VIO" and np.all(np.isfinite(result[0]))
        and np.isfinite(result[3]) and result[3] > 0.0,
        "state=%s sigma=%.2f" % (result[2], result[3]),
    )
    failed = False
    try:
        nav.update(0.05, gps_failed, None, 50.0, mag_heading_rad=float("nan"))
    except ValueError:
        failed = True
    check("EKF: invalid sensor samples are rejected explicitly", failed)


def test_vehicle_watchdog():
    uav = MockVehicle("watchdog", seed=1, watchdog_timeout_s=0.5)
    uav.set_velocity_ned(5.0, 0.0, 0.0)
    uav.advance(0.4)
    still_active = uav.watchdog_action == "NOMINAL" and uav.sp[0] == 5.0
    uav.advance(0.2)
    uav.advance(0.01)
    tripped = uav.watchdog_action == "WATCHDOG_HOLD" and np.all(uav.sp == 0.0)
    uav.set_velocity_ned(1.0, 0.0, 0.0)
    recovered = uav.watchdog_action == "NOMINAL" and uav.sp[0] == 1.0
    snapshot = uav.sensor_snapshot()
    telemetry_complete = all(
        key in snapshot for key in (
            "timestamp_s", "position_ned_m", "velocity_ned_mps",
            "imu_accel_ned_mps2", "barometer_altitude_m",
            "mag_heading_rad", "optical_flow_velocity_ne_mps",
            "heartbeat_age_s", "watchdog_action",
        )
    )
    check(
        "Vehicle watchdog/telemetry: deterministic stale-command hold, recovery, sensor record",
        still_active and tripped and recovered and telemetry_complete,
        "action=%s keys=%d" % (uav.watchdog_action, len(snapshot)),
    )


def test_safety_edge_cases():
    gf = Geofence([(0, 0), (100, 0), (100, 100), (0, 100)], margin=10.0)
    boundary_ok = gf.inside((0.0, 50.0))
    gf.add_zone((50.0, 50.0), 10.0, 0.0, 10.0)
    action, command = gf.check((50.0, 50.0, -50.0), (0.0, 0.0, 0.0), 5.0, 50.0)
    invalid_polygon_rejected = False
    try:
        Geofence([(0, 0), (1, 1), (2, 2)])
    except ValueError:
        invalid_polygon_rejected = True
    queue = StoreForward(cap_bytes=100.0)
    queue.put(0.0, 80.0, ttl=1.0)
    queue.drain(2.0, 0.1, 0.0)
    expired_removed = queue.used == 0.0 and len(queue.q) == 0
    oversized_rejected = False
    try:
        queue.put(2.0, 101.0)
    except ValueError:
        oversized_rejected = True
    check(
        "Safety: geofence boundaries, zero-distance NFZ, and invalid polygon checks",
        boundary_ok and action == "NFZ_ESCAPE" and np.all(np.isfinite(command))
        and invalid_polygon_rejected,
        "NFZ action=%s, boundary=%s" % (action, boundary_ok),
    )
    check(
        "Store-forward: expired data releases capacity and oversized data is rejected",
        expired_removed and oversized_rejected,
        "used=%.1f bytes, dropped=%d" % (queue.used, queue.dropped),
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["verify"]:
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from swarmos_flight.verify_sitl_suite import main

        raise SystemExit(main(sys.argv[2:]))
    args = sys.argv[1:]; sitl = args[args.index("--sitl") + 1] if "--sitl" in args else None; which = [a for a in args if a in ("all", "gps", "leader", "deck", "mule", "fence", "handover", "deconflict", "ekf", "watchdog", "safety")] or ["all"]
    if "all" in which or "gps" in which: test_gps_dropout(sitl)
    if not sitl:
        if "all" in which or "ekf" in which: test_navigation_fusion_and_sensor_failures()
        if "all" in which or "watchdog" in which: test_vehicle_watchdog()
        if "all" in which or "safety" in which: test_safety_edge_cases()
        if "all" in which or "leader" in which: test_leader_failure()
        if "all" in which or "deck" in which: test_deck_landing()
        if "all" in which or "mule" in which: test_mule()
        if "all" in which or "fence" in which: test_fence()
        if "all" in which or "handover" in which: test_handover_pnr()
        if "all" in which or "deconflict" in which: test_deconflict()
        print("\n%d/%d checks passed" % (sum(RES), len(RES)))
