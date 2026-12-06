"""Generate the stand-in input files (clearly SYNTHETIC) in the exact formats of the real data, so every loader can be tested and the sim runs end-to-end
until you replace them with real files:
  python gen_data.py era5   -> ../data/generated/era5_like_9.5N_72E.csv       (10 years hourly; climatology-shaped, NOT reanalysis)
  python gen_data.py ais 3  -> ../data/generated/ais_synthetic_3days.csv      (mmsi,time_utc,lat,lon,type,dark; N days)
  python gen_data.py eez    -> ../data/generated/eez_test_polygon.geojson     (polygon built from the approximate 200 nm arc; format test only)"""
import sys, csv, json, datetime as dt, numpy as np
from aircraft import solar_clear_w_m2
def era5(path, years=10, y0=2015, lat=9.5, lon=72.0, seed=7):
    rng = np.random.default_rng(seed); H = 8760
    mean_u = np.array([6.5, 5.5, 4.5, 4.5, 6.5, 11.0, 11.5, 10.5, 8.0, 5.0, 5.0, 6.0])              # monthly mean 100 m wind speed, m/s (climatology-shaped assumption)
    dir_from = np.array([60, 65, 80, 150, 235, 250, 255, 255, 250, 200, 90, 60.0])                  # prevailing direction wind blows FROM (deg), NE monsoon -> SW monsoon
    clr = np.array([0.88, 0.90, 0.85, 0.75, 0.65, 0.42, 0.40, 0.42, 0.52, 0.62, 0.70, 0.82])        # mean cloud transmissivity (monsoon cloudy)
    mid = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])+15
    rows = []
    def ar1(n, tau): a = np.exp(-1/tau); e = rng.normal(size=n)*np.sqrt(1 - a*a); z = np.empty(n); z[0] = rng.normal()
    def ar(n, tau):
        a = np.exp(-1/tau); z = np.empty(n); z[0] = rng.normal(); e = rng.normal(size=n)*np.sqrt(1 - a*a)
        for i in range(1, n): z[i] = a*z[i-1] + e[i]
        return z
    for k in range(years):
        yr = y0 + k; scale = np.exp(rng.normal(0, 0.07)); t = np.arange(H); doy = t//24 + 1
        mu = np.interp(doy, mid, mean_u, period=365)*scale; dr = np.interp(doy, mid, np.unwrap(np.radians(dir_from)), period=365) if False else None
        ang = np.radians(dir_from); ux = np.interp(doy, mid, -np.sin(ang), period=365); uy = np.interp(doy, mid, -np.cos(ang), period=365)   # mean vector toward (E,N)
        n = np.hypot(ux, uy); ux, uy = ux/n, uy/n
        iso = np.sin(2*np.pi*(doy/45.0 + rng.uniform())) * 0.15 * (doy > 140) * (doy < 275)                                   # monsoon active/break cycles
        u = mu*(1 + iso + 0.18*ar(H, 36.0))*ux + 1.2*ar(H, 18.0)*(-uy); v = mu*(1 + iso + 0.18*ar(H, 36.0))*uy + 1.2*ar(H, 18.0)*ux
        sp = np.clip(np.hypot(u, v), 0.3, 28.0); wd = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
        hr = (t % 24) + 0.5 + (lon - 82.5)/15.0 + 5.5 - 0.0                                                                   # local solar time from UTC hour
        hr_loc = ((t % 24) + 0.5 + lon/15.0) % 24
        cs = solar_clear_w_m2(lat, doy, hr_loc); kt = np.clip(np.interp(doy, mid, clr, period=365) + 0.20*ar(H, 14.0), 0.08, 1.0); ghi = cs*kt; cc = np.clip(100*(1 - kt) / 0.9, 0, 100)
        t0 = dt.datetime(2021, 1, 1)                                                                                  # non-leap calendar, year label replaced
        for i in range(H): rows.append((str(yr) + ( t0 + dt.timedelta(hours=i)).strftime("-%m-%dT%H:%M"), round(float(sp[i]), 2), int(wd[i]), int(ghi[i]), int(cc[i])))
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["time", "wind_speed_100m", "wind_direction_100m", "shortwave_radiation", "cloud_cover"]); w.writerows(rows)
    print("wrote", path, len(rows), "rows; mean wind %.2f m/s" % np.mean([r[1] for r in rows]))
def ais(path, days=3, seed=3):
    import theater as T
    rng = np.random.default_rng(seed); vt, vp, vais, vh, vs = T.vessels_init(rng); NV = len(vt); steps = days*96; t0 = dt.datetime(2026, 7, 1); kochi = T.xy(9.93, 76.27)
    mid = {"cargo": 419, "kochi": 419, "fish": 419, "intruder": 0}; MM = {"cargo": (351, 636, 538, 563), "kochi": (419,), "fish": (419,), "intruder": (0,)}
    ids = [str(MM[t][i % len(MM[t])]*10**6 + 100000 + i) if t != "intruder" else "D%05d" % i for i, t in enumerate(vt)]; tname = {"cargo": "cargo", "kochi": "passenger", "fish": "fishing", "intruder": "unknown"}
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["mmsi", "time_utc", "lat", "lon", "type", "dark"])
        for q in range(steps):
            vh = vh + rng.normal(0, 0.15, NV)*(vt == "fish") + rng.normal(0, 0.15, NV)*(vt == "intruder")
            kb = np.where(vt == "kochi")[0]; hk = np.arctan2(kochi[1] - vp[kb, 1], kochi[0] - vp[kb, 0]); vh[kb] = np.where(vp[kb, 0] > 780e3, np.pi, hk*0.1)
            vp = vp + np.c_[np.cos(vh), np.sin(vh)]*vs[:, None]*900.0
            ca = vt == "cargo"; vp[ca, 0] = np.where(vp[ca, 0] > 1060e3, 0.0, np.where(vp[ca, 0] < 0, 1060e3, vp[ca, 0])); ko = vt == "kochi"; vp[ko, 0] = np.where(vp[ko, 0] < 0, 0.0, vp[ko, 0])
            fi = (vt == "fish") | (vt == "intruder"); lim = np.where(vt == "intruder", 260e3, 1000e3); lo = np.where(vt == "intruder", 20e3, 150e3)
            refl = fi & ((vp[:, 0] < lo) | (vp[:, 0] > np.minimum(lim, T.coast_x(vp[:, 1]) - 10e3))); vh = np.where(refl, np.pi - vh, vh); vp[:, 0] = np.where(fi, np.clip(vp[:, 0], lo, np.minimum(lim, T.coast_x(vp[:, 1]) - 10e3)), vp[:, 0]); vp[:, 1] = np.clip(vp[:, 1], 5e3, 450e3)
            ts = (t0 + dt.timedelta(minutes=15*q)).strftime("%Y-%m-%dT%H:%M:%SZ"); lat = vp[:, 1]/110.57e3 + T.LAT0; lon = vp[:, 0]/109.8e3 + T.LON0
            for i in range(NV): w.writerow([ids[i], ts, round(float(lat[i]), 4), round(float(lon[i]), 4), tname[vt[i]], int(not vais[i])])
    print("wrote", path, steps*NV, "rows,", NV, "vessels,", int((~vais).sum()), "dark")
def eez(path):
    import theater as T
    B = T._DEFAULT_BORDER; lat = B[:, 1]/110.57e3 + T.LAT0; lon = B[:, 0]/109.8e3 + T.LON0; ring = [[float(a), float(b)] for a, b in zip(lon, lat)] + [[78.0, float(lat[-1])], [78.0, float(lat[0])], [float(lon[0]), float(lat[0])]]
    json.dump({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"note": "TEST polygon built from the approximate arc, NOT the official EEZ"}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}, open(path, "w"))
    print("wrote", path)
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "era5": era5("../data/generated/era5_like_9.5N_72E.csv")
    elif k == "ais": ais("../data/generated/ais_synthetic_%dd.csv" % int(sys.argv[2]), days=int(sys.argv[2]))
    elif k == "eez": eez("../data/generated/eez_test_polygon.geojson")
