# Pitch notes vs this simulator: what was implemented, corrected, rejected
Source: the notes pasted on 2026-11-25 (RPS Swarm X poster text). Numbers below come from `results/relief_runs.json`, `results/failure_test.json`, `code/aero_estimate.py`, `code/cost_model.py`.

## Implemented (code in `theater.py`: `n_standby`, `relief`, `float_docks`, `inject_fail`)
| Note | What was built | Result (12 m, licensed radio, 1 seed per row) |
|---|---|---|
| Role allocation by Contract Net bids | Standby drones bid for a station that needs relief: bid = charge - 0.02 x travel hours; best bid wins | used inside the relief logic below |
| Make-before-break battery handoff | A flying drone below 55 % charge asks for relief; a charged standby drone launches, reaches the same station (< 5 km), only then the old drone is released to dock | handoffs per year: 183 (6 standby at islands), 404 (6 standby + 5 floating docks), 690 (10 standby) |
| Floating docking stations | 5 platforms on the border line (25 km inside it); assumed 150 W charger, 4 berths each; no platform engineering done | see table |
| Self-healing mesh test | Kill k relays for 48 h, compare against control | mean airborne-drones-with-route 77 % -> 68 % (2 killed; 4 killed gave the same 68 %); hourly step, so the 3-5 s reaction cannot be tested here |

| Config (stress year / normal year) | station slots with a flying drone | border line coverage | airborne drones with route |
|---|---|---|---|
| R0 docking only | 70.8 / 69.7 % | 64.7 / 64.2 % | 67 / 66 % |
| R1 +6 standby at islands | 71.4 / 69.5 % | 68.6 / 67.1 % | 55 / 57 % |
| R2 +6 standby + 5 floating docks | 76.1 / 73.8 % | 77.5 / 75.2 % | 51 / 51 % |
| R3 +10 standby + 5 floating docks | 74.9 / 73.2 % | 76.8 / 75.7 % | 43 / 47 % |
Reading: floating docks near the line raise border coverage by ~11-13 points, but "0 second gap" is NOT achieved (stations are occupied 74-76 % of the time; the limit is energy and wind, not handoff logic) and route connectivity gets worse (transiting drones leave the chain). 10 standby is no better than 6. Anchoring a 120 m platform in 2-3 km deep water 90-185 km west of the islands is unproven and not costed.

## Corrected (the notes contradict this airframe or physics)
- Wingspan 5.5-6.5 m with 15-25 m2 solar: a 6 m AR-18 wing has about 2 m2 of area. This project uses 12-15 m (8-12.5 m2 wing).
- "3.5-6 kW solar": that is a peak figure. The 12 m wing gives about 1.3 kW peak (6.4 m2 x 21 % x 1 kW/m2), much less on a daily average and in cloud.
- LiFePO4 8 kWh / 2000 cycles: at 100-160 Wh/kg that pack weighs 50-80 kg, more than the whole 25-40 kg drone. The sim uses 350 Wh/kg silicon-anode packs (14-26 kg). The LiFePO4 fallback does not fit this airframe; the real options are shallower depth of discharge or pack replacement.
- "110 km/h top speed is needed to beat 40-50 km/h wind": holding station needs airspeed above the wind (~50 km/h), not 110 km/h. The sim's maximum is 14.2 m/s (51 km/h) at 300 W; 30 m/s would need roughly 3 kW. 25-30 kt wind resistance in the notes matches the sim's 14.2 m/s.
- 12 h endurance with shift rotation: this project's target is continuous 24 h flight; rotation would need about twice the fleet.
- "Coverage fell because of 12 m/s wind": it was the monsoon-stress year (cloud x0.7 in Jun-Sep), not a 12 m/s wind. With CD0 0.0178 the 12 m line coverage went 64.7 -> 52.6 %. Adding 1-2 drones (3-5 % of the fleet) will not restore 90 %: even the baseline never reached 90 %.
- UWB ranging between drones: UWB reaches ~100-200 m, not the 55 km hop spacing.
- Battery warning (150-600 cycles): added to `cost_model.py` as OPEX: replacing the pack every 1.5 years (ASSUMED interval) costs about 186k-497k USD per year for 38 x 12 m drones and 346k-922k USD for 38 x 15 m (placeholder unit prices).

## Not implemented here (and why)
- Pipeline-inspector layer, laser methane detector, multispectral leak detection: the Lakshadweep/open-sea theatre has no onshore pipelines; needs route data and a separate low-altitude mission profile. Payload swapping is covered by `make_ac(payload=...)`, not a robotic swap bay.
- 1000-3000 m relay altitude: radio horizon would grow from ~70 km to ~170 km, climb costs only ~170 Wh. But monsoon winds are usually stronger above the surface layer (check with ERA5 pressure levels) and the sim has no altitude layer. Worth a separate study.
- GPS-denied VIO, wave-deck landing with AprilTag/IR beacons, boids, Raft consensus, stigmergy, geofencing, edge-AI fusion, data mule: flight-software topics for the SwarmOS project, not this fleet-level hourly sim. A data mule at 8 m/s needs about 3.5 h per 100 km, so it is a latency fix measured in hours.
- Cluster of 12-16 drones per platform (4 relay + 2 inspector + 6 charging + 2-4 standby): replaced by 38 barrier slots plus 6-10 standby.

## Update 2026-11-30: items that were "not implemented" are now built
- GPS-denied fallback, Boids, Raft, stigmergy, geofence, deck landing, data mule, edge-AI hook -> `swarmos_flight/` (mock-tested, SITL untested).
- 1000-3000 m relay layer, climb/wind-shear model, 900/850/700 hPa winds, cluster-vs-barrier toggle -> `code/altitude_layer.py`, `ALTITUDE_LAYER.md`.
- Pipeline inspector with TDLAS, terrain following, inspector/relay role handoff -> `mode_b/`.

## Update 2026-12-01: the list of nine items (triage and status)
| Item | Decision | Where |
|---|---|---|
| Autonomous thermal and dynamic soaring | Dynamic soaring already existed (CasADi optimal control, `code/soaring_opt.py`, used only in gales). Thermal soaring: estimate only, no controller: even at 1.5 m/s lift and 30 % of daylight spent climbing it saves about 35 W average (about 7 % of the pack per day); it breaks station-keeping, does not exist at night, and monsoon cells bring rain/downdrafts | `code/thermal_check.py`, `results/thermal_check.json` |
| GPS-denied navigation (VIO) | Already built last round (simulated optical-flow/VIO dead reckoning, switch + re-acquisition); real VIO needs a camera pipeline | `swarmos_flight/nav_fallback.py` |
| Onboard heavy YOLO | Budget study: heavy continuous YOLO is NOT advisable on this drone. Hotel load 20.8 W -> 45.8 W (YOLOv8x on Orin NX) or 60.8 W (AGX Orin); in the monsoon window flying 74 % -> 72 / 69 %, border line coverage 35 % -> 31 / 27 %. A light model with cueing (YOLOv8s on Orin Nano, 15 % duty, +4.8 W) costs about nothing (74 %, 35 %) | `code/edge_ai_budget.py`, `results/edge_ai_budget.json` |
| Moving ship deck landing / target tracking | Already built last round (deck predictor, quiet-window commit); tracking uses ship telemetry | `swarmos_flight/safety.py` |
| Solar-aware energy management (day/night, cloud) | Day/night and cloud forcing already existed. New: dynamic eco reserve from a solar forecast (`solar_aware=True`, persistence or perfect forecast): +0.5-0.8 points of station occupancy and line coverage, inside seed noise | `code/theater.py`, `results/policy_summary.md` |
| Multi-drone collision avoidance (altitude separation) | Built: altitude bands (station 100/130/160 m by slot, transit layers above) + CPA resolver where the lower-priority drone yields vertically. At sea the traffic is sparse (55 km spacing): only transit flights cross the chain, so near misses are rare (1 in 6 simulated hours-long trials without bands, 0 with) | `swarmos_flight/deconflict.py` |
| Mid-air area and target handover | Built: REQUEST_RELIEF/OFFER/ACCEPT/STATE/ACK/DONE protocol, global track IDs never change, old drone releases only after the ACK; works with 60 % message loss; if no relief answers the old drone holds until its reserve and the gap is reported | `swarmos_flight/handover.py` |
| Handover trigger and point-of-no-return | Built: standalone calculator and a `dock_policy="pnr"` option in the fleet sim. Result (config R2): availability +0.3-0.4 points, route share +2-4 points, but flying time -3 points (it docks earlier), line coverage unchanged | `swarmos_flight/pnr_calculator.py`, `results/policy_summary.md` |
| CAD / 3D | Built: parametric STL/OBJ, browser viewer, three-view, spec/mass/CG; visual/packaging only | `cad/` |
