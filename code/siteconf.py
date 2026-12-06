"""Site + tech configuration: Southern Arabian Sea corridor, 9.5N (user-supplied data)."""
import numpy as np
from math import gamma
from aircraft import Aircraft, solar_clear_w_m2, G, RHO

LAT = 9.5
W100_MEAN, WEIBULL_K = 9.0, 2.2          # wind at 100 m flight altitude (user data)
Z0 = 2e-4
IRR_MEAN = 230.0                          # 24h-mean irradiance W/m^2 (user data), 30% scattered cloud
TX_DBM = 30.0
# hotel load budget (W, average) derived from the 1 W radio
HOTEL = dict(radio_mesh_rider_class=7.0,          # Doodle Labs mini-OEM 2.4 GHz datasheet: 1 W Tx, avg 5 W @50% duty, 8 W peak Tx
             flight_computer_autopilot=6.0, ais_adsb_rx=1.0, eo_ir_gimbal_25pct_duty=3.75, thermal_misc=3.0)
HOTEL_W = sum(HOTEL.values())             # ~24.9 W
# real-data anchored: Maxeon Gen III cell 23.1-24.3%, laminated flexible panel loses ~1 pt (24.29->23.33%), Pmax temp coeff -0.29 %/C
# (~30 C above STC in tropical sun -> x0.91) => 0.233*0.91 = 0.21; Amprius SiCore cell 450 Wh/kg -> pack ~350 Wh/kg (78%)
TECH = dict(eta_prop=0.70, solar_eff=0.21, solar_cover=0.80, CD0=0.013, batt_wh_kg=350.0, solar_kgm2=0.70)

def w10_from_w100(w100):
    return w100 * np.log(10 / Z0) / np.log(100 / Z0)

def airframe(span, AR, batt_kg, struct_k=0.035, fixed_kg=3.0, margin=1.10, **over):
    """Mass model: fixed (avionics, radios, sensor, motors/props) + structure + battery + cells, x margin."""
    t = {**TECH, **over}
    S = span**2 / AR
    m_struct = struct_k * span**2.2 * (AR / 25.0)**0.6
    m_solar = t["solar_kgm2"] * S * t["solar_cover"]   # SoftBank/HAPS-class module target < 0.7 kg/m2
    mass = (fixed_kg + m_struct + batt_kg + m_solar) * margin
    return Aircraft(name=f"b{span:g}_AR{AR:g}_B{batt_kg:g}", mass=mass, span=span, AR=AR, CD0=t["CD0"],
                    eta_prop=t["eta_prop"], solar_eff=t["solar_eff"], solar_cover=t["solar_cover"],
                    batt_kg=batt_kg, batt_wh_kg=t["batt_wh_kg"], hotel_w=HOTEL_W)

def clear_mean_24h(lat=LAT):
    d = np.arange(1, 366); h = np.arange(0, 24, 0.25) + 0.125
    return float(np.mean([solar_clear_w_m2(lat, dd, h).mean() for dd in d]))
