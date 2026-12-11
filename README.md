# PRIME_OW1

PRIME_OW1 is a simulation and verification project for solar-powered aircraft. It models maritime connectivity in the Arabian Sea and Lakshadweep and civilian methane pipeline inspection. The repository includes Python flight and mission models, headless mock verification, a local PX4/Gazebo Offboard bench, and optional C++17 telemetry analysis.

## Quick start

From the repository root with Python 3.10 or later, install the Python dependencies and run the two-vehicle mock pipeline check.

```sh
python -m pip install -r requirements.txt
python -m swarmos_flight.verify_sitl_suite --vehicles 2 --output results/sitl_mock_report.json
```

Run the standalone Python checks with `python swarmos_flight/sitl_test.py all`, `python mode_b/test_mode_b.py`, or `python -m unittest discover -s code -p test_sixdof.py`. For year-scale experiments and data requirements, see the [simulation run guide](HOWTO.md) and [input data guide](DATA_NEEDED.md).

## Repository structure

| Area | Contents |
| --- | --- |
| [Simulation](code/) | Six-degree-of-freedom flight dynamics, soaring and battery models, weather and coverage scenarios, RF network simulation, and a hash-linked event ledger. |
| [SwarmOS](swarmos_flight/README.md) | Python flight and mission coordination, mock vehicles, and headless pipeline verification. The local PX4/Gazebo Offboard bench uses its own simulator state. |
| [Mode B pipeline inspection](mode_b/README_modeB.md) | Synthetic terrain, a methane plume and TDLAS detector, and a pipeline inspection mission. |
| [C++17 avionics analysis](avionics_core_cpp/) | CMake and pybind11 kernels for closest approach, constant-wind return-energy margin, and recorded setpoint freshness. The package uses the original Python calculations when the extension is absent. |
| [CAD and studies](cad/README.md) | Airframe geometry and viewers. Study artifacts are available in [results](results/) and [figures](figures/). |

## Verification status

| Check | Recorded result |
| --- | --- |
| Mock pipeline | All 9 checks passed in the saved two-drone run. The scenario uses a 20 ms simulation step and checks leak detection, navigation hold and battery return, deterministic replay, and ledger integrity. Maximum observed host work per tick was 8.16 ms. [JSON report](results/sitl_validation_report.json) |
| C++17 replay | The compiled backend matched the Python reference on 1,500 frames of 50 Hz mock telemetry. Analysis p99 was 0.156 ms on the test host, including binding calls. The standalone kernels recorded zero `new` or `new[]` calls over 10,000 iterations. [Verification report and build instructions](docs/AVIONICS_CPP_REPORT.md) |
| Local PX4/Gazebo bench | The bench schedules velocity and attitude setpoints at 50 Hz. The saved run requested PX4 and marked it `unavailable` because `mavsdk-grpc` was missing. Live PX4 timing and trajectory tracking remain unverified. [Bench setup](swarmos_flight/README.md#headless-pipeline-verification) |

## Historical simulation studies

The following results use the original experiment configurations. See the [original package README](results/README_part1_original.md) for the baseline and the [reconciliation notes](NOTES_RECONCILIATION.md) for subsequent studies.

### What was implemented
**Part 2 (15 items)** - all in `code/theater.py` (v2 flags) plus `sensors.py`, `radio_mac.py`, `data_io.py`:
| Item | Implementation |
|---|---|
| 1 Coast handling | `coast_mode="standoff"`: predictive docking when wind pushes a drone toward Kerala (60 km guard), pin only as last resort. `ditch` and `pin` kept for comparison. Planned ditching + 72 h boat recovery is WORSE (flying 88% vs 94% stress) |
| 2/7/14 Airframes 13/14/15 m | `make_ac(span, AR, batt_kg, payload)`; runs C6/C7/C4 |
| 3/5/12 Radio interference / MAC | OFDM MCS table, 8-sector switched beam, SINR with channel plan, half-duplex sharing, MAC efficiency, Rician fading, EIRP cap |
| 4/11 Island docking | `dock=True`: 5 gateway islands x 4 docks, charge from sun + 150 W charger, triggers: SoC<20 %, wind > 1.05 x max airspeed, coast threat |
| 6/13 Radar variants | `payload="radar_lite"` (Echodyne class, calibrated 3.5 km) and `"radar_maritime"` (ELM-2025S class, 37 km, +8 kg, duty-cycled 48 W); sensor ranges from physics in `sensors.py` |
| 8/14 More seeds | 3 stress + 3 normal for headline configs, 1-2 for ablations (see table) |
| 9/15 Loaders | `era5=`, `eez=`, `ais=` in `run_year`; tested with synthetic files |
| 10 DATA_NEEDED | one guide |

**Part 1 (make honest results more real)**: link failure is now Rician fading (not a flat 0.5 %); rates come from an MCS table (not Shannon x 0.6); detection ranges from AIS horizon / EO-IR pixel+extinction / radar equation (not fixed constants); R2 antenna fixed (4 patches cannot cover 360 deg at 14 dBi -> 8 sectors, +0.5 kg); CD0 checked by component build-up; coverage-scaling and speed studies added.

### Results by configuration

Values are mean and standard deviation over seeds. Stress runs represent a monsoon-stress year.
Full table: `results/RESULTS_TABLE.md`, figure `figures/part2_summary.png`.
| Config | Year | seeds | flying % | flying+docked % | drones with route % | one piece % | border line cov % | dark seen % |
|---|---|---|---|---|---|---|---|---|
| C0 original package model | stress | 3 | 93.8+-0.7 | 93.8 | 78.8+-3.6 | 70.5+-4.7 | 64.6+-4.4 | 66.8 |
| C0 original package model | normal | 3 | 98.1+-0.6 | 98.1 | 77.5+-1.8 | 71.5+-2.6 | 67.4+-2.6 | 68.4 |
| C2 realistic radio+MAC, licensed | stress | 3 | 93.7+-0.7 | 93.7 | 65.1+-3.0 | 71.7+-5.1 | 64.3+-4.3 | 57.4 |
| C2 realistic radio+MAC, licensed | normal | 3 | 98.0+-0.6 | 98.0 | 63.8+-2.0 | 73.1+-2.1 | 67.2+-2.5 | 59.2 |
| C1 licence-exempt (EIRP 36 dBm) | stress | 2 | 93.6+-1.0 | 93.6 | 19.7+-0.8 | 11.3+-0.1 | 63.4+-5.7 | 56.6 |
| C3 + docking + standoff (12 m) | stress | 3 | 89.2+-2.2 | 97.0+-0.6 | 67.2+-1.2 | 70.0+-3.7 | 61.3+-5.5 | 53.6 |
| C3 + docking + standoff (12 m) | normal | 3 | 91.6+-1.7 | 98.6+-0.1 | 66.1+-2.4 | 68.8+-3.6 | 62.4+-1.7 | 54.7 |
| C4 15 m / 26 kg | stress | 3 | 91.8+-1.2 | 99.3+-0.1 | 56.1+-2.8 | 47.9+-3.4 | 42.6+-4.4 | 38.0 |
| C4 15 m / 26 kg | normal | 3 | 93.6+-1.4 | 99.9+-0.0 | 53.3+-3.1 | 47.2+-1.4 | 41.7+-2.2 | 37.6 |
| C5 15 m + maritime radar | stress | 2 | 88.8 | 96.3 | 48.2 | 38.3 | 34.8 | 41.6 |
| C7 14 m / C6 13 m / C8 radar-lite 12 m | stress | 1 | 91.6 / 90.8 / 85.6 | 98.9 / 98.1 / 91.6 | 62 / 66 / 62 | 57 / 64 / 64 | 51 / 58 / 59 | 47 / 52 / 52 |

### Observations from the simulations
1. **Internet continuity**: realistic MAC/interference lowers "airborne drones with a route to a gateway" from ~79 % to ~65 %; swarm one-piece stays ~70 %. With licence-exempt EIRP (36 dBm) it collapses to ~20 % / ~11 %: **2.4 GHz mesh at 55 km hops needs a licence** (or shorter hops / more drones).
2. **Docking**: raises flying+docked to 97-99 %, but flying drops to 89-92 % and border line coverage does not improve. It keeps airframes safe, it does not improve the mission.
3. **99 % target**: reached only as "flying + docked" (15 m: 99.3-99.9 %). As strictly "aloft" it is NOT reached (max ~98 % normal year with no docking, 12 m). The 15 m airframe is worse for line coverage/connectivity (longer dock charge time) - a heavier drone is not automatically better.
4. **Radar**: the "+40 W, +1.5 kg radar that sees dark ships at 40 km" is not supported by datasheets. Echodyne-class (45 W) sees a 25 m2 fishing boat only at ~5.5 km, a 8 m2 intruder at ~4 km. A real 20 NM maritime radar is 0.5-1 kW class and several kg; as a duty-cycled 8 kg variant it makes the swarm worse (C5). Recommendation: EO/IR + AIS for this airframe class; radar only on a larger separate platform.
5. **Speed**: with a 5 MHz channel, access rate median ~30-44 kbps and 256 kbps for ~1.5 % of users (JJA window `results/speed_study.json`). 1 Mbps for almost nobody (<1 %). The old "256 kbps" was an optimistic cap. A wider channel (20 MHz) would be needed; not simulated.
6. **Area-wide internet**: ~296,000 km2 of open sea beyond terrestrial coverage; 80 % coverage needs ~60 drones, 95 % ~80 (licensed, 44 km access radius); licence-exempt 130-170. 38 drones serve ~22-25 %.
7. **Drag**: component build-up CD0 = 0.0164-0.0178 (assumed 0.013). With 0.0178 the 12 m C3 stress year drops: line coverage 64.7 -> 52.6 %, route 67 -> 60 %, flying+docked 97.5 -> 94.1 %.
8. **Battery**: Amprius SiCore datasheet: 150-600 cycles (to 80 %); daily cycling => pack replacement every 1-2 years unless depth of discharge is shallow. Not in the sim's cost model.
9. **Forcing matters**: on the ERA5-like file (synthetic climatology, mean 7.2 m/s) the normal-year C3 run gives flying 85 %, flying+docked 90 % (energy-starved cloudy months), route 68 %, one piece 79 %, line coverage 67 %. Real ERA5 will change all numbers - run `DATA_NEEDED` item 1.

### Model limits
- All wind/solar/AIS/EEZ inputs are STAND-INS; no real ERA5/EEZ/AIS could be downloaded in the build sandbox (no internet). `download_era5.py` and `convert_ais.py` were tested only on mock data.
- Radar `rcs_ref=10 m2`, clutter derating, EO/IR optics, dock capture wind limits, charger power, MAC duty/efficiency, 8 kg radar mass are ASSUMED (flagged in code).
- Ablation configs have 1-2 seeds; differences of a few percent are within seed noise (std 1-5 %).
- `dock_soc`, `gale_frac` were tuned on 900 h windows of the package's own (harsh) synthetic wind; re-tune on real ERA5.
- Costs are placeholders (`cost_model.py`), not quotes. Spar check: bending strength governs; full structure mass is not recomputed.

### 2026-11-25 pitch-notes update
See `NOTES_RECONCILIATION.md` (implemented / corrected / rejected, with numbers). New code: `n_standby`, `relief`, `float_docks`, `inject_fail` in `run_year`; studies `run_relief.py`, `run_failure.py`; battery-replacement OPEX in `cost_model.py`. Headline: relief handoff with floating docks on the border raises border line coverage ~65 -> ~77 % but not route connectivity (67 -> 51 %), and does not give a gap-free presence.

### 2026-11-30 flight, altitude and pipeline update
`swarmos_flight/` (flight-software layer, `README.md` inside), `ALTITUDE_LAYER.md` (3D relay layer: 9 relays at 3000 m reach 88 % route share vs 74 % for 30 relays at 100 m, but only in the top level and under assumed cloud/jet), `mode_b/` (pipeline inspector, `README_modeB.md`). New code: `code/altitude_layer.py`, `code/run_altitude.py`.

### 2026-12-01 flight and energy policy update
Triage and results are in `NOTES_RECONCILIATION.md` (last section). New: `swarmos_flight/{pnr_calculator,handover,deconflict}.py` (+ tests, 22 checks in `sitl_test.py all`), `code/edge_ai_budget.py`, `code/thermal_check.py`, `code/run_policy.py`, `cad/`; `theater.py` gained `dock_policy="pnr"`, `solar_aware=True`, `forecast=`. Headline: heavy continuous YOLO costs 4-8 points of flying time and 4-8 points of border coverage; PNR and solar-aware policies change results by a few points at most.
