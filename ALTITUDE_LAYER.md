# High-altitude relay layer (Prompt 2) - `code/altitude_layer.py`, `code/run_altitude.py`
Relay-chain drones may fly at 100-3000 m; the 8 border-line drones stay low. Study: heavy-monsoon window (1500 h from day 154, stress year, seeds 600/601), 12 m / 14 kg airframe, licensed 2.4 GHz R2 radio. Tables: `results/altitude_summary.md`, `results/altitude_spacing_table.json`.

**1. Radio horizon and spacing** (4/3-earth horizon, 30 dBm + 14 dBi sectors, 6 dB margin, per-hop rate after 0.7 MAC efficiency and half-duplex relaying):
| altitude | air-air horizon | tower(40 m)-air horizon | spacing for 256 kbps/hop | for 1 Mbps/hop |
|---|---|---|---|---|
| 100 m | 71 km | 58 km | 71 km (horizon-limited) | 71 km |
| 500 m | 160 km | 102 km | 160 km | 160 km |
| 1000 m | 226 km | 136 km | 226 km | 177 km (budget-limited) |
| 2000 m | 319 km | 182 km | 250 km (budget) | 177 km |
| 3000 m | 391 km | 218 km | 250 km (budget) | 177 km |
Above ~1000 m the link budget, not the horizon, sets the spacing. (The prompt's 70 -> 170 km matches the 1 Mbps spacing.)

**2. Energy**: climb to 2000 m = 173 Wh ideal (m g h), 314 Wh at 55 % climb efficiency (ASSUMED), 3000 m = 471 Wh (about 10 % of the 4.9 kWh pack). Power and speed are density-scaled (same lift coefficient: power x sqrt(rho0/rho), true airspeed x the same factor). Solar above the cloud deck: cloud base 1500 m, tops 3500 m (ASSUMED) - the cloud share of irradiance is recovered linearly with altitude.

**3. Wind**: `WindProfile` = power law, synthetic monsoon-jet factors (x1.15 / 1.30 / 1.05 at 900/850/700 hPa in Jun-Sep, x1.05 / 1.00 / 0.75 otherwise; NOT reanalysis) or an ERA5 pressure-level CSV (`time,u_900,v_900,u_850,v_850,u_700,v_700`, optional `z_900,z_850,z_700`; `load_pressure_levels`). Auto rule: a relay flies at the highest level where wind <= 0.9 x max true airspeed and the hold power <= 240 W; it descends at once, climbs only after 2 good hours and > 50 % charge.

**4. Results** (mean of 2 seeds):
| Config | fleet (relays) | relay spacing | flying % | flying+docked % | route % | line cov % | mean relay alt | forced descents/yr |
|---|---|---|---|---|---|---|---|---|
| A: 100 m, 60 km (current) | 44 (30) | 60 km | 70 | 95 | 74 | 31 | 100 m | 0 |
| A: fixed 1000 m | 23 (9) | 150 km | 75 | 90 | 64 | 34 | 965 m | 0 |
| A: fixed 2000 m | 23 (9) | 150 km | 77 | 91 | 66 | 34 | 1938 m | 0 |
| A: fixed 3000 m | 23 (9) | 150 km | 78 | 97 | 88 | 34 | 2970 m | 0 |
| A: auto drop | 23 (9) | 150 km | 69 | 96 | 75 | 33 | 1985 m | 1799 |
| A: auto, power-law wind (harsher aloft) | 23 (9) | 150 km | 68 | 96 | 62 | 34 | 1101 m | 5025 |
| B: clusters, 100 m, 60 km | 44 (24) | 60 km | 67 | 95 | 54 | 57 | 100 m | 0 |
| B: clusters, auto drop | 32 (12) | 150 km | 64 | 97 | 70 | 60 | 1955 m | 2634 |
Reading: 9 relays at 3000 m beat 30 relays at 100 m on route share (88 % vs 74 %) with half the fleet, but only at 3000 m; at 1000-2000 m the 150 km spacing is too long and route share drops to 64-66 %. The "drop when winds are strong" rule keeps drones safe but, because the chain is spaced for 3000 m, every descent breaks hops (route 75 %). Cluster layout B has more line drones (12 vs 8) and local docks: higher line coverage (57-60 % vs 31 %) and station occupancy, lower route share; it is not a like-for-like comparison with A.
Caveats: the 3000 m advantage depends strongly on the assumed cloud deck (solar) and on the synthetic jet; the 8 line drones are unchanged so line coverage barely moves in A; sensor range is not extended by altitude; airspace permission for 1-3 km is not modelled; one window, 2 seeds.
