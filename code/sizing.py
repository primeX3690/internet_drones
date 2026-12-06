"""Closure sizing: smallest span at which solar+battery(+soaring) closes the energy balance
on the worst day of year at a given latitude. Mass model is a coarse HAPS-class scaling (tunable)."""
import numpy as np, json
from aircraft import *

def daily_solar_wh_m2(lat, doy, cf=0.55):
    h = np.arange(0, 24, 0.1) + 0.05
    return float(np.sum(solar_clear_w_m2(lat, doy, h)) * 0.1 * cf)

def design(span, lat, doy, AR=25, hotel=60.0, soar_gain=0.0, batt_wh_kg=300.0, fixed_kg=6.0,
           eta=0.62, cf=0.55, cover=0.75, eff=0.22, cd0=0.014, struct=0.05):
    """Return dict(closed, mass, power, ...) for a given span; soar_gain = fraction of propulsion power saved."""
    m = 20.0
    for _ in range(60):
        ac = Aircraft(mass=m, span=span, AR=AR, hotel_w=hotel, CD0=cd0, eta_prop=eta, solar_cover=cover, solar_eff=eff)
        P, V = ac.p_level(); P *= (1 - soar_gain)
        Pl = P + hotel
        night_h = 24 - 0.1 * np.sum(solar_clear_w_m2(lat, doy, np.arange(0, 24, 0.1) + 0.05) > 20)
        batt = (Pl * (night_h + 2)) / (batt_wh_kg * 0.85) / 1.0
        m_new = fixed_kg + struct * span**2.2 + batt + 0.45 * ac.solar_area
        if not np.isfinite(m_new) or m_new > 800:
            return dict(span=span, mass=float('inf'), P_prop=float('inf'), V=0, e_sol=0, e_load=1, batt_kg=0, closed=False)
        if abs(m_new - m) < 1e-3: break
        m = 0.5 * m + 0.5 * m_new
    ac = Aircraft(mass=m, span=span, AR=AR, hotel_w=hotel, CD0=cd0, eta_prop=eta, solar_cover=cover, solar_eff=eff)
    P, V = ac.p_level(); P *= (1 - soar_gain)
    e_sol = daily_solar_wh_m2(lat, doy, cf) * ac.solar_area * ac.solar_eff * 0.95 * 0.9  # MPPT + charge losses
    e_load = (P + hotel) * 24
    return dict(span=span, mass=m, P_prop=P, V=V, e_sol=e_sol, e_load=e_load, batt_kg=batt, closed=e_sol >= e_load)

def min_span(lat, doy, **kw):
    for b in np.arange(4, 60, 0.25):
        d = design(b, lat, doy, **kw)
        if d["closed"]: return d
    return None

if __name__ == "__main__":
    rows = []
    OPT = dict(eta=0.74, cf=0.72, cover=0.85, eff=0.25, cd0=0.012, batt_wh_kg=400.0, struct=0.035)
    for scen, base in (("BASELINE", {}), ("OPTIMISTIC", OPT)):
      print("==", scen)
      for lat in (10, 25, 40, 50):
        wd = 355 if lat > 0 else 172   # winter solstice
        for label, kw0 in [("solar only, hotel 60W", {}),
                          ("solar only, hotel 30W", dict(hotel=30.0)),
                          ("solar + soaring saves 30%", dict(soar_gain=0.3)),
                          ("solar + soaring saves 30%, hotel 30W", dict(soar_gain=0.3, hotel=30.0))]:
            kw = {**base, **kw0}
            d = min_span(lat, wd, **kw)
            rows.append(dict(scenario=scen, lat=lat, case=label, **{a: (float(b) if not isinstance(b, bool) and not isinstance(b, np.bool_) else bool(b)) for a, b in (d or {}).items()}))
            if d: print(f"lat {lat:2d}  {label:38s} min span {d['span']:5.1f} m  mass {d['mass']:5.1f} kg  batt {d['batt_kg']:4.1f} kg  P_prop {d['P_prop']:5.0f} W")
            else: print(f"lat {lat:2d}  {label:38s} no closure <60 m")
    json.dump(rows, open("sizing_results.json", "w"), indent=1)
