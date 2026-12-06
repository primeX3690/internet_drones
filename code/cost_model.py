"""Rough-order-of-magnitude cost model. EVERY unit price below is a PLACEHOLDER ASSUMPTION (low/high), not a quote - no vendor price could be obtained.
Replace the UNIT table with real quotes (see ../RFQ_list.md) and rerun: python cost_model.py"""
import json
USD_INR = 85.0                                                                   # assumed exchange rate
UNIT = {   # (low, high) in USD
 "silicon-anode cells, per kWh (pack incl. BMS)": (1500.0, 4000.0), "flexible solar module, per m2 (laminated)": (600.0, 1500.0), "carbon airframe, per kg structure": (400.0, 1200.0),
 "motor+prop+ESC set": (1500.0, 4000.0), "flight computer + IMU/GNSS + redundancy": (2000.0, 6000.0), "mesh radio + 8-sector antenna array": (3000.0, 9000.0),
 "AIS receiver": (500.0, 2000.0), "EO/IR gimbal": (8000.0, 30000.0), "maritime radar (lite)": (10000.0, 25000.0), "maritime radar (ELM-2025S/Osprey class)": (150000.0, 500000.0),
 "island dock + charger + capture system, each": (30000.0, 120000.0), "gateway radio + tower integration, each": (15000.0, 50000.0), "recovery boat + crew per year": (60000.0, 150000.0),
 "integration/test labour per drone": (10000.0, 40000.0)}
def drone_cost(ac, payload="eoir", sector_array=True):
    kWh = ac.batt_wh/1e3; m_struct = 0.035*ac.span**2.2*(ac.AR/25.0)**0.6; res = {}
    for k in ("low", "high"):
        i = 0 if k == "low" else 1; c = UNIT["silicon-anode cells, per kWh (pack incl. BMS)"][i]*kWh + UNIT["flexible solar module, per m2 (laminated)"][i]*ac.solar_area/ac.solar_cover*ac.solar_cover
        c += UNIT["carbon airframe, per kg structure"][i]*m_struct + UNIT["motor+prop+ESC set"][i] + UNIT["flight computer + IMU/GNSS + redundancy"][i] + UNIT["mesh radio + 8-sector antenna array"][i]
        c += UNIT["AIS receiver"][i] + UNIT["EO/IR gimbal"][i] + UNIT["integration/test labour per drone"][i]
        if payload == "radar_lite": c += UNIT["maritime radar (lite)"][i]
        if payload == "radar_maritime": c += UNIT["maritime radar (ELM-2025S/Osprey class)"][i]
        res[k] = c
    return res
def fleet_capex(ac, n=38, n_docks=5, n_gateways=5, payload="eoir", spares=0.15, recovery_boats=1):
    d = drone_cost(ac, payload); out = {}
    for k, i in (("low", 0), ("high", 1)):
        out[k] = d[k]*n*(1 + spares) + n_docks*UNIT["island dock + charger + capture system, each"][i] + n_gateways*UNIT["gateway radio + tower integration, each"][i] + recovery_boats*UNIT["recovery boat + crew per year"][i]
    return d, out
if __name__ == "__main__":
    import sys; sys.path.insert(0, "."); from theater import make_ac
    rows = []
    for nm, af, pl in (("12 m EO/IR", (12, 18, 14), "eoir"), ("15 m EO/IR", (15, 18, 26), "eoir"), ("15 m maritime radar", (15, 18, 26), "radar_maritime"), ("12 m radar-lite", (12, 18, 14), "radar_lite")):
        ac = make_ac(*af, pl); d, f = fleet_capex(ac, payload=pl); rows.append(dict(config=nm, mass_kg=round(ac.mass, 1), per_drone_usd=[round(d["low"]), round(d["high"])], fleet_38_usd=[round(f["low"]), round(f["high"])], fleet_38_inr_crore=[round(f["low"]*USD_INR/1e7, 1), round(f["high"]*USD_INR/1e7, 1)]))
        print(rows[-1])
    # battery replacement OPEX (Amprius SiCore datasheet: 150-600 cycles to 80 % -> replace the pack about every 1.5 years under daily cycling; interval ASSUMED)
    for nm, af in (("12 m", (12, 18, 14)), ("15 m", (15, 18, 26))):
        ac = make_ac(*af, "eoir"); per = [UNIT["silicon-anode cells, per kWh (pack incl. BMS)"][i]*ac.batt_wh/1e3 for i in (0, 1)]; ox = [round(p*38/1.5) for p in per]; print("battery replacement OPEX, 38 x %s fleet, per year (USD): %s" % (nm, ox)); rows.append(dict(config=nm + " battery OPEX per year USD", value=ox))
    json.dump(dict(note="PLACEHOLDER unit costs, not quotes", unit=UNIT, rows=rows), open("../results/cost_rom.json", "w"), indent=1)
