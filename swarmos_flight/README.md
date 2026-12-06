# SwarmOS flight-software layer (Prompt 1)
Companion-computer layer in Python. Talks to PX4 through `px4_interface.Px4MavsdkVehicle` (MAVSDK-Python, offboard velocity control) or to the built-in `MockVehicle`.
| Module | Content |
|---|---|
| `nav_fallback.py` | GPS health monitor (fix, satellites, HDOP, innovation gate = spoof/jump), dead reckoning from optical-flow/VIO velocity, GPS<->VIO switching with hysteresis, uncertainty bound (distance + bias random walk), 12 s smooth re-acquisition, LOITER/RTL advice when sigma is too large |
| `swarm_coord.py` | Boids (separation/alignment/cohesion/goal), stigmergy (pheromone grid + softmax task choice), Raft-lite (terms, randomised timeouts, heartbeats that replicate a state dict with majority ack), simulated network with loss/latency/failures |
| `safety.py` | Dynamic geofence (polygon, altitude band, time-limited no-fly circles), moving-ship deck landing (ship heave/pitch/roll model, sinusoid-bank deck predictor, TRACK->DESCEND->COMMIT->WAVEOFF logic with quiet-window commit), data mule (priority store-and-forward + controller) |
| `pnr_calculator.py` | Return energy with wind, point-of-no-return (time and position to turn back) and relief trigger (replacement ETA + buffer) |
| `handover.py` | Make-before-break area and track handover over a lossy bus (global track IDs preserved) |
| `deconflict.py` | Altitude bands + CPA resolver |
| `edge_ai.py` | `TargetClassifier` Protocol, stub classifier, latency-budgeted `EdgeAIHook` |
| `sitl_test.py` | Test scenarios: GPS dropout, leader failure (+ boids, stigmergy), deck landing, data mule, geofence/NFZ, edge-AI hook |

Run: `python sitl_test.py all` (mock vehicles, 22 checks, about 2 minutes). Against PX4 SITL: start SITL (`make px4_sitl gz_x500`), `pip install mavsdk`, `python sitl_test.py gps --sitl udp://:14540`, then in the PX4 shell set `SYS_FAILURE_EN=1` and use `failure gps off` / `failure gps ok`.

Status and limits (read this):
- All 15 checks pass on the MOCK vehicle. The MAVSDK adapter and the SITL path were NOT run in the build sandbox (no PX4, MAVSDK or network). Expect to adjust telemetry calls and offboard setup.
- "VIO" is simulated optical-flow velocity dead reckoning with a bias random walk, not real visual odometry. Replace `flow_velocity()` with your VIO/flow stream.
- Deck landing uses simulated ship telemetry (position, velocity, deck height, tilt). AprilTag/IR-beacon detection is not implemented; the landing logic compensates deck motion only.
- Raft-lite does elections and state replication; it has no log compaction, membership change or persistence. Only Python is provided (no C++).
- Mock numbers: GPS loss detected in 0.1 s; during a 120 s outage the true error stayed inside the filter's 3-sigma bound (max 35.8 m vs sigma 15.2 m); re-acquisition correction speed 3.2 m/s; Raft failover 0.54 s; deck touchdown 0.35 m horizontal, 1.25 m/s relative vertical speed.
