# HOWTO
Requirements: Python 3.10+, numpy, scipy, matplotlib (`pip install numpy scipy matplotlib`). shapely is no longer needed.

1. Smoke test (1 minute): `cd code && python test_all.py`
2. One configuration, one year (~60-90 s): 
   ```python
   from theater import *
   ac = make_ac(12, 18, 14, "eoir")            # span m, aspect ratio, battery kg, payload
   r = run_year(ac, 600, True, v2=True, eirp_cap=False, dock=True, coast_mode="standoff")
   ```
   `v2=False` gives the original package model; `eirp_cap=True` is the licence-exempt power limit; `coast_mode` = pin | ditch | standoff; `h0=, hours=` run a window.
3. Whole experiment batch (about 1.5 h on one core, resumable): `python run_part2.py ../results/part2_runs.json` then `python make_report.py`
4. Other studies: `python coverage_scaling.py`, `python speed_study.py`, `python run_sens.py`, `python aero_estimate.py`, `python cost_model.py`
5. Real data: see `DATA_NEEDED.md` (ERA5 -> `era5=`, EEZ -> `eez=`, AIS -> `ais=`).
6. Regenerate stand-in files: `python gen_data.py era5|ais 3|eez`
7. Relief / floating docks: `python run_relief.py stress` and `python run_relief.py normal` (about 3.5 min each); self-healing test: `python run_failure.py`
8. Flight layer: `cd swarmos_flight && python sitl_test.py all`; altitude layer: `cd code && python run_altitude.py` (twice; resumable); Mode B: `python mode_b/test_mode_b.py`
9. CAD: `cd cad && python airframe_cad.py` then open `viewer_12m.html`; policies: `cd code && python run_policy.py stress` / `normal`; edge-AI budget: `python edge_ai_budget.py`; thermal estimate: `python thermal_check.py`
