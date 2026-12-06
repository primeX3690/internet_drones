# PRIME-OW1: Persistent Ocean Drone Swarm (feasibility package, simulation only)

Online technical report: https://claude.ai/artifact/Phm7FXuSx2WbLW257cNodd
Nothing here has been validated by wind-tunnel, structural, battery, radio or flight tests. See "Real versus synthetic" below.

## 1. Final concept
- Airframe PRIME-OW1: 12 m span, aspect ratio 18, 31.1 kg (14 kg battery, 4.9 kWh; 6.4 m2 cells at 21% effective), minimum-power flight 108 W at about 8 m/s, maximum sustained airspeed 14.3 m/s (300 W), 4 g structure, ventilated battery bay.
- Airborne wind turbines do not work (net power is always negative); wind is used only through dynamic soaring in gales and on a relay buoy.
- Theatre: southern Arabian Sea between Kerala and Lakshadweep (68-78 E, 7.5-12 N). Gateways: five Lakshadweep islands (Agatti, Kavaratti, Minicoy, Androth, Kalpeni) with fibre backhaul via the Kochi-Lakshadweep submarine cable (about 1,870 km, 2 x 100 Gbps initial capacity, 11 islands).
- Layout: a border barrier along the approximate 200 nautical mile EEZ limit west of Lakshadweep (356 km, drones about 55 km apart), plus relay chains from the island gateways, 38 drones in total; the 5 drones next to gateways are anchors with a higher power cap and faster return.

## 2. Results (38 drones, monsoon-stress year / normal year; 1-3 simulated years each)
| Quantity | Stress | Normal |
|---|---|---|
| Drones aloft | 93.7% | 98.7% |
| At least one drone connected to a gateway | 90.5% | 92.0% |
| Share of alive drones with a route to a gateway | 77% (worst 10% of hours: about 1-3%) | 77% |
| Swarm in one piece | 69% of hours (up to 22-26 pieces) | 73% |
| Border line within 25 km of a drone, mean | 64% | 70% |
| AIS ships crossing the border: observed / alert within 1 h | 72% / 67% | 82% / 77% |
| Dark ships crossing the border: observed / alert within 1 h | 66% / 63% | 72% / 67% |
| Detection reports delivered / within 5 min | 95.2% / 90.8% | 98.6% / 89.0% |
| Open sea (beyond terrestrial coverage) within 30 km of a connected drone | 21% | 22% |
| Users beyond terrestrial coverage that can reach a drone | 9% | 9% |
| User rate with 2.4 GHz patch antennas (pointing loss included) | 256 kbps cap met for all reachable users | same |
| User rate with 900 MHz omni | median 168 kbps; 2.7% get 256 kbps | same |
| Users getting 1 Mbps | 0% | 0% |

Comparisons (monsoon stress): border barrier covers the border line 64-68% of the time versus 30% for an area grid, and sees dark ships 66% versus 35%. A denser barrier (35 km, 43 drones) reaches 71%. An upwind offset in the monsoon is worse (56%). Without anchors and with slow return, shore link falls to 67% and line coverage to 36%. Five island gateways beat one gateway (shore link 90.5% versus 84.9%). Fibre backhaul is never the bottleneck; the radio mesh is.

## 3. What is implemented (code/)
aircraft.py, siteconf.py, fastsim.py: airframe, technology, year energy simulation | soaring_opt.py: dynamic soaring optimal control | sixdof.py: linearised 6-DOF gust response
theater.py: integrated theatre simulation (geography and island gateways, flight and energy with wind-aware drift/return, anchors, multi-gateway routing with per-flow bandwidth sharing, directional-antenna pointing loss, store-and-forward relay, leader election, hash-linked DAG ledger, synthetic ship traffic, border-crossing detection)
dag_ledger.py: DAG ledger | download_era5.py, real_forcing.py, run_real.py: real wind data run (older area-grid model) | run_theater.py: experiments

## 4. Real versus synthetic
Real or taken from published sources: Kochi-Lakshadweep cable (route, 11 islands, 2 x 100 Gbps), solar cell and module figures, silicon-anode cell energy density, radio power from a mesh-radio datasheet, buoy wind statistics used to sanity-check the seasonal wind shape, radio horizon and link budget physics.
Approximate: island and gateway coordinates, Kerala coast line, EEZ limit (computed as the western edge of 200 nm circles around the islands and coast, not the official boundary; see data/eez_arc_approx_latlon.csv).
Synthetic: hourly wind speed, direction and cloud (could not be downloaded from the sandbox), all ship traffic (cargo lanes, fishing, intruders; 28% dark), detection probabilities, user demand (256 kbps per user).

## 5. Limits you must keep in mind
- Continuous internet and continuous border surveillance are not achieved: drones with a route to a gateway are 77% of the fleet on average, one piece 69-73% of hours, border line covered 64-70% of the time.
- 99% aloft time in monsoon stress is not reached (93.7%); a 15 m / 51.8 kg airframe gets 98.4% in an earlier area-grid study.
- Radio model: each link on its own channel (no interference or MAC), half-duplex relay factor 0.5, 10 dB fade margin, 14 dBi patch pointing loss model assumed (Gaussian error, 6 degrees, plus 0-3 dB sector scalloping). Not validated.
- The DAG ledger is a simplified hash DAG, not the IOTA protocol; leader election is a simple stable rule; no encryption, jamming or real sensor models.
- At 38 drones the monsoon wind (about 9 m/s mean, up to 14+ m/s at 100 m) pushes drones off station; about 4.5% of drone-hours are spent pinned against the mainland coast limit.
See HOWTO.md for the steps that need your data or hardware.
