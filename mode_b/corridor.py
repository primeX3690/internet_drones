"""Pipeline corridor: sample route, synthetic terrain, waypoint generation with terrain-following altitude (30-80 m AGL) and cellular coverage map.
The route and the terrain are SYNTHETIC (coast of Kerala, Kochi -> Kozhikode, about 145 km). Replace ROUTE_LL and terrain() with a surveyed route and a real DEM (SRTM/Cartosat) for use."""
import csv
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
LAT0, LON0 = 9.95, 76.28
ROUTE_LL = [(9.95, 76.28), (10.10, 76.22), (10.35, 76.14), (10.60, 76.05), (10.85, 75.95), (11.05, 75.86), (11.20, 75.80)]
def ll_to_xy(lat, lon): return np.c_[(np.asarray(lon) - LON0)*111320.0*np.cos(np.radians(LAT0)), (np.asarray(lat) - LAT0)*110570.0]
def terrain(x, y):
    """Synthetic coastal-plain relief (m above sea level): 5-70 m with hills and valleys."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    z = 6 + 22*(0.5 + 0.5*np.sin(x/4800 + 0.7*np.sin(y/9000)))*(0.5 + 0.5*np.sin(y/6500 + 1.3)) + 14*np.sin(x/1500 + y/2300)**2 + 9*np.sin(y/700)**2 + 8*np.sin(y/260)**2
    return np.maximum(z, 1.0)
def build_route(spacing=100.0):
    P = ll_to_xy(*np.array(ROUTE_LL).T); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); S = np.r_[0, np.cumsum(seg)]; s = np.arange(0, S[-1], spacing)
    xy = np.c_[np.interp(s, S, P[:, 0]), np.interp(s, S, P[:, 1])]; return s, xy, terrain(xy[:, 0], xy[:, 1])
def terrain_following(s, z, agl_target=50.0, agl_min=30.0, agl_max=80.0, look_m=1000.0, grade=0.15):
    """Altitude MSL profile valid in BOTH flight directions: stays >= terrain + agl_min over a look-ahead window, aims at agl_target, and never climbs/descends faster than `grade`.
    Steep downhill/valley sections can exceed agl_max; the fraction is reported (the profile never trades clearance for the ceiling)."""
    ds = float(s[1] - s[0]); w = int(look_m/ds)*2 + 1; floor = maximum_filter1d(z, size=w, mode="nearest") + agl_min; target = uniform_filter1d(maximum_filter1d(z, size=w, mode="nearest"), size=w, mode="nearest") + agl_target - 10.0
    alt = np.maximum(floor, target)
    for _ in range(3):
        for i in range(len(alt) - 2, -1, -1): alt[i] = max(alt[i], alt[i + 1] - grade*ds)
        for i in range(1, len(alt)): alt[i] = max(alt[i], alt[i - 1] - grade*ds)
    agl = alt - z; return alt, agl, dict(min_agl=float(agl.min()), max_agl=float(agl.max()), frac_in_band=float(np.mean((agl >= agl_min - 1e-6) & (agl <= agl_max))), frac_above_max=float(np.mean(agl > agl_max)), max_grade=float(np.max(np.abs(np.diff(alt)))/ds))
def towers(route_len, gap=(55e3, 95e3), spacing=9e3):
    """Cell towers every 9 km along the route (1 km lateral offset), none inside the synthetic coverage gap."""
    s = np.arange(0, route_len, spacing); return s[(s < gap[0]) | (s > gap[1])]
def write_sample_csv(path, spacing=250.0):
    s, xy, z = build_route(spacing); alt, agl, st = terrain_following(s, z); lat = LAT0 + xy[:, 1]/110570.0; lon = LON0 + xy[:, 0]/(111320.0*np.cos(np.radians(LAT0)))
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["s_m", "lat", "lon", "x_m", "y_m", "terrain_msl_m", "alt_msl_m", "agl_m"])
        for i in range(len(s)): w.writerow([round(s[i], 1), round(lat[i], 6), round(lon[i], 6), round(xy[i, 0], 1), round(xy[i, 1], 1), round(z[i], 1), round(alt[i], 1), round(agl[i], 1)])
    return st
