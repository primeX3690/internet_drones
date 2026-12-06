"""Sensor range physics for the border-surveillance payloads (replaces the hard-coded 50 km / 25 km detection constants).
AIS (VHF line of sight), EO/IR (pixel + atmospheric extinction + search duty), X/Ku-band radar (radar equation, Swerling-I, sea clutter, radar horizon).
All parameters are in SENSOR dict; those marked ASSUMED are not from a datasheet and must be replaced after a field test."""
import numpy as np
K_B = 1.380649e-23
def horizon(h1, h2): return 3.57*(np.sqrt(h1) + np.sqrt(h2))*1e3         # 4/3-earth radio/optical horizon, metres
# target classes used in theater.py: antenna/superstructure height (m), radar cross-section (m2), length (m), thermal contrast (K)
TARGET = {"cargo": dict(h=20.0, rcs=3000.0, size=200.0, dT=6.0), "kochi": dict(h=15.0, rcs=800.0, size=60.0, dT=4.0),
          "fish": dict(h=4.0, rcs=25.0, size=15.0, dT=2.0), "intruder": dict(h=3.0, rcs=8.0, size=8.0, dT=2.0)}
SENSOR = dict(
    # AIS receiver: VHF 162 MHz, Class-A 12.5 W / Class-B 2-5 W ships, receiver -107 dBm (ITU-R M.1371 reference sensitivity)
    ais_rx_sens_dbm=-107.0, ais_ship_tx_dbm=33.0, ais_gain_db=4.0, ais_pd=0.95,
    # EO/IR gimbal: 640x512 MWIR/LWIR, 12 um pixel, 100 mm lens (IFOV 120 urad) - representative class, ASSUMED
    eo_ifov_rad=120e-6, eo_pixels_needed=3.0, eo_beta_per_km=0.12, eo_beta_monsoon_mult=1.5, eo_dT_min=0.1,
    eo_duty=0.25, eo_sweep_s=120.0, eo_pd_look=0.5,
    radar_pfa=1e-6, radar_clutter_db_per_ms=0.8,
)
# Radar variants, CALIBRATED TO DATASHEET RANGES (radar equation r^-4 scaling from one published reference range):
#  lite     = Echodyne EchoGuard/EchoFlight class (K-band ESA, 0.82 kg, 45 W operating): sea vessel/vehicle tracked at 3.5 km (EchoGuard brochure);
#             reference RCS 10 m2 is ASSUMED. Continuous operation.
#  maritime = airborne maritime AESA of the ELTA ELM-2025S / Leonardo Osprey class: small boat typically up to 20 NM = 37 km, but 0.5-1.0 kW power and
#             several kg (Osprey processor alone ~6 kg). Duty-cycled here (1-minute burst every 12 min, 500 W peak) so that the AVERAGE is ~48 W.
RADAR = {"lite": dict(r_ref=3500.0, rcs_ref=10.0, avg_w=45.0, mass_kg=1.5, scans_per_step=3.0, source="Echodyne EchoGuard brochure 3.5 km; EchoFlight 0.82 kg, 45 W"),
         "maritime": dict(r_ref=37000.0, rcs_ref=10.0, avg_w=48.0, mass_kg=8.0, scans_per_step=1.0, source="ELTA ELM-2025S small boat 20 NM, 0.5-1 kW; Osprey 6 kg processor; duty 8% x 500 W + 8 W standby; mass ASSUMED 8 kg")}
def ais_range(ttype, h_drone=100.0, S=SENSOR):
    """Min of VHF line of sight and link-budget range."""
    h = TARGET[ttype]["h"]; los = horizon(h_drone, h)
    fspl_max = S["ais_ship_tx_dbm"] + 2.0 + S["ais_gain_db"] - S["ais_rx_sens_dbm"]               # dB path loss allowed
    r_km = 10**((fspl_max - 32.44 - 20*np.log10(162.0))/20.0)
    return float(min(los, r_km*1e3))
def eo_range(ttype, h_drone=100.0, monsoon=False, S=SENSOR):
    t = TARGET[ttype]; r_geo = t["size"]/(S["eo_pixels_needed"]*S["eo_ifov_rad"])
    beta = S["eo_beta_per_km"]*(S["eo_beta_monsoon_mult"] if monsoon else 1.0)
    r_ext = np.log(max(t["dT"]/S["eo_dT_min"], 1.01))/beta*1e3
    return float(min(r_geo, r_ext, horizon(h_drone, t["h"])))
def eo_search_prob(S=SENSOR):
    """Probability that a target in range is imaged in a 15-minute step by a gimbal that spends eo_duty of its time sweeping 360 deg."""
    sweeps = 900.0*S["eo_duty"]/S["eo_sweep_s"]; return float(1 - (1 - S["eo_pd_look"])**sweeps)
def radar_pd(r_m, ttype_or_rcs, variant="lite", w10=5.0, h_drone=100.0, h_target=None, S=SENSOR):
    """Swerling-I Pd per step. SNR(r) = SNR(Pd=0.5)*(R_ref/r)^4*(rcs/rcs_ref) / clutter(w10); zero beyond the radar horizon."""
    Rd = RADAR[variant]; rcs = TARGET[ttype_or_rcs]["rcs"] if isinstance(ttype_or_rcs, str) else ttype_or_rcs
    ht = TARGET[ttype_or_rcs]["h"] if isinstance(ttype_or_rcs, str) else h_target
    snr50 = np.log(0.5)/np.log(S["radar_pfa"]); snr50 = 1.0/snr50 - 1.0                                  # SNR at which Pd = 0.5 (about 18.9 = 12.8 dB)
    snr = snr50*(Rd["r_ref"]/np.maximum(r_m, 1.0))**4*(rcs/Rd["rcs_ref"])*10**(-S["radar_clutter_db_per_ms"]*np.maximum(w10 - 5.0, 0.0)/10)
    pd1 = S["radar_pfa"]**(1.0/(1.0 + snr)); pd = 1 - (1 - pd1)**Rd["scans_per_step"]
    return np.where(r_m <= horizon(h_drone, ht), pd, 0.0)
def radar_range(ttype, variant="lite", w10=5.0, S=SENSOR, pd_min=0.5):
    r = np.linspace(500, 80e3, 1600); p = radar_pd(r, ttype, variant, w10, S=S); ok = np.where(p >= pd_min)[0]
    return float(r[ok[-1]]) if len(ok) else 0.0
if __name__ == "__main__":
    for tt in TARGET:
        print(tt, "AIS %.0f km | EO/IR %.0f km (monsoon %.0f) | radar lite %.1f km | radar maritime calm %.0f km, w10=12 %.0f km | horizon %.0f km" % (
            ais_range(tt)/1e3, eo_range(tt)/1e3, eo_range(tt, True)/1e3, radar_range(tt, "lite", 4.0)/1e3, radar_range(tt, "maritime", 4.0)/1e3, radar_range(tt, "maritime", 12.0)/1e3, horizon(100, TARGET[tt]["h"])/1e3))
    print("EO/IR search prob per 15 min: %.2f" % eo_search_prob())
