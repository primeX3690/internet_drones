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

Run: `python sitl_test.py all` (mock vehicles, 22 checks, about 2 minutes). Against PX4 SITL: start SITL (`make px4_sitl gz_x500`), `pip install "mavsdk<4"`, `python sitl_test.py gps --sitl udp://:14540`, then in the PX4 shell set `SYS_FAILURE_EN=1` and use `failure gps off` / `failure gps ok`.

Status and limits (read this):
- All 15 checks pass on the MOCK vehicle. The MAVSDK adapter and the SITL path were NOT run in the build sandbox (no PX4, MAVSDK or network). Expect to adjust telemetry calls and offboard setup.
- "VIO" is simulated optical-flow velocity dead reckoning with a bias random walk, not real visual odometry. Replace `flow_velocity()` with your VIO/flow stream.
- Deck landing uses simulated ship telemetry (position, velocity, deck height, tilt). AprilTag/IR-beacon detection is not implemented; the landing logic compensates deck motion only.
- Raft-lite does elections and state replication; it has no log compaction, membership change or persistence. Only Python is provided (no C++).
- Mock numbers: GPS loss detected in 0.1 s; during a 120 s outage the true error stayed inside the filter's 3-sigma bound (max 35.8 m vs sigma 15.2 m); re-acquisition correction speed 3.2 m/s; Raft failover 0.54 s; deck touchdown 0.35 m horizontal, 1.25 m/s relative vertical speed.

## Headless pipeline verification

From the repository root, run `python -m swarmos_flight.verify_sitl_suite --vehicles 2`.
The existing script also accepts `python swarmos_flight/sitl_test.py verify --vehicles 2`.
The report defaults to `results/sitl_validation_report.json`. The command exits 1 when a requested check fails.

The mock scenario uses a 20 ms simulated step, the repository's Dryden gust model, the Mode B TDLAS detector, and the PNR calculator. It checks leak detection against a leak-free run, GPS loss followed by hold and battery return, synthetic sensor samples, and ledger replication and tamper rejection. It also compares seeded trace hashes and measures work per tick on the host.

To run the Offboard bench, start 1–10 disarmed Gazebo x500 PX4 SITL instances on the same host with distinct spawn positions and IDs. Instance numbers start at 0 and use the default UDP ports `14540` through `14549`. MAVSDK uses a separate local gRPC port starting at `50051` per instance. [PX4 multi-vehicle instructions](https://docs.px4.io/main/en/sim_gazebo_gz/multi_vehicle_simulation), [PX4 UDP port allocation](https://docs.px4.io/main/en/simulation/).

```sh
python -m pip install mavsdk-grpc
python -m swarmos_flight.verify_sitl_suite --backend px4 --vehicles 2
```

The bench takes off, submits neutral velocity and attitude setpoints in separate 50 Hz phases, checks the reported flight mode at the end of each phase, then verifies disarm after landing. Timing measures application-side RPC completion against the 20 ms schedule. MAVLink wire rate and trajectory tracking require separate measurements. The bench and mock mission use independent simulator state. [MAVSDK Offboard API](https://mavsdk.mavlink.io/main/en/cpp/guide/offboard.html), [MAVSDK gRPC package](https://pypi.org/project/mavsdk-grpc/).
