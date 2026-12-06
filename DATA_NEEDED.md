# DATA_NEEDED - single guide (what is real, what is stand-in, what to send me)

Legend: **STAND-IN** = generated/assumed in this zip, replace it. **FOUND** = taken from a public source (see `data/vendor_and_regulatory_data.csv`). **YOURS** = only you can obtain it.

| # | Input | Status now | How to replace (one command) | Where it plugs in |
|---|---|---|---|---|
| 1 | ERA5 wind + solar, 9.5N 72E, 2015-2024 | STAND-IN: `data/generated/era5_like_9.5N_72E.csv` (climatology-shaped, mean 7.2 m/s; NOT reanalysis). Sandbox had no internet. | on your PC: `python code/download_era5.py 9.5 72.0 2015 2024 era5_theatre.csv` then send me the CSV | `run_year(..., era5="era5_theatre.csv", era5_year=0..9)` |
| 2 | Official EEZ polygon | STAND-IN: 200 nm arc approximation (`data/eez_arc_approx_latlon.csv`). I cannot say which border segment you must guard - that is your tasking decision (options below). | download marineregions.org World EEZ (free form), convert to GeoJSON (QGIS: Export > GeoJSON), save the Indian EEZ | `run_year(..., eez="india_eez.geojson")` (loader takes the west-most crossing per latitude between 8.5-11.5N; change `lat_min/lat_max/side` in `data_io.load_eez` for another segment) |
| 3 | Real AIS, >= 1 month, 7.5-12N 68-77.5E | STAND-IN: `data/generated/ais_synthetic_3d.csv` (3 days, made by the sim's own traffic model) | get export (Navy/Coast Guard, commercial, Global Fishing Watch - check terms), then `python code/convert_ais.py in.csv ais.csv --mmsi ... --time ... --lat ... --lon ... --type ... [--dark-file sar.csv]` | `run_year(..., ais="ais.csv")` (month is replayed in a loop) |
| 4 | Payload decision EO/IR vs radar | DECIDED BY SIM: see README. Radar with useful range does not fit the power budget. | choose; vendor numbers are in the CSV | `make_ac(..., payload="eoir"|"radar_lite"|"radar_maritime")` |
| 5 | Battery cell + solar datasheets | FOUND for Amprius SiCore (450/400/315-345 Wh/kg, 150-600 cycles). Solar module: NOT found. | RFQ in `RFQ_list.md` | `TECH` in `code/siteconf.py` |
| 6 | Radio/antenna datasheets + spectrum | FOUND: India 865-867 MHz = 200 kHz max carrier; 2.4 GHz rules conflict between sources (36 dBm EIRP assumed). Radio vendor datasheet NOT found. | ask WPC/DoT in writing; RFQ | `radio_mac.RADIO2`, `EIRP_CAP_DBM`, flag `eirp_cap=` |
| 7 | Island surveyed coordinates, tower heights, gateway permission | PARTLY: positions checked against official island bounds (all inside). Tower heights (40 m) and permissions are YOURS. | survey / Lakshadweep administration | `GW_ALL`, `ISL` in `code/theater.py` |
| 8 | Wind-tunnel / flight-test drag, mass, power | STAND-IN: component build-up gives CD0 0.0164-0.0178 (package assumed 0.013). Hand calculation, not CFD. | test an airframe, send CD0, mass, power at 8-9 m/s | `TECH["CD0"]` |
| 9 | Cost quotes | STAND-IN: placeholder ranges in `code/cost_model.py` (not quotes) | RFQ | `cost_model.UNIT` |

Segment options for item 2 (your decision): (a) west outer limit of the Lakshadweep EEZ facing the main east-west shipping lane (default, 356 km); (b) southern limit near Minicoy/Eight Degree Channel facing the Maldives; (c) west limit off the Kerala mainland. The sim guards one polyline at a time.
