"""Loaders so that a user file can replace each synthetic input: ERA5 wind/solar CSV, EEZ boundary (CSV lat,lon | GeoJSON line/polygon), AIS CSV.
Pure numpy/json/csv (no shapely/geopandas needed). Frame: x east, y north in metres from (68.0E, 7.5N)."""
import csv, json, numpy as np
LAT0, LON0 = 7.5, 68.0
def xy(lat, lon): return np.array([(np.asarray(lon) - LON0)*109.8e3, (np.asarray(lat) - LAT0)*110.57e3])

# ------------------------------------------------------------------ ERA5 wind + solar
def load_era5(path):
    """CSV columns: time, wind_speed_100m, wind_direction_100m (deg, wind blows FROM), shortwave_radiation (W/m2), cloud_cover. Also accepts the synthetic-file names."""
    sp, dr, sw, cc = [], [], [], []
    for r in csv.DictReader(open(path)):
        if str(r.get("time", ""))[5:10] == "02-29": continue                                  # drop leap days so every year has 8760 hours
        sp.append(float(r.get("wind_speed_100m") or r.get("wind_speed_100m_ms"))); dr.append(float(r.get("wind_direction_100m") or r.get("wind_from_deg")))
        sw.append(float(r.get("shortwave_radiation") or r.get("ghi_Wm2_cloudy") or 0.0)); cc.append(float(r.get("cloud_cover") or 0.0))
    return np.array(sp), np.array(dr), np.array(sw), np.array(cc)
def era5_years(path): return len(load_era5(path)[0]) // 8760
def era5_forcing(path, year_idx, n, seed):
    """Returns (uvX, grad, ghi, wc) exactly like swarm_cov.build_forcing: uvX = (X offshore-west, Y north) wind m/s; ghi (n, 8760); wc speed."""
    from fastsim import _ar1
    sp, dr, sw, _ = load_era5(path); a, b = year_idx*8760, (year_idx + 1)*8760
    if b > len(sp): raise ValueError("ERA5 file has only %d hours (need %d)" % (len(sp), b))
    sp, dr, sw = sp[a:b], dr[a:b], sw[a:b]; th = np.radians(dr); uv = np.c_[sp*np.sin(th), -sp*np.cos(th)]
    rng = np.random.default_rng(seed); ghi = sw[None, :]*np.clip(1 + 0.08*_ar1(rng, n, 6.0), 0.6, 1.3)       # small per-drone cloud variability around the reanalysis value
    grad = np.stack([_ar1(np.random.default_rng(seed + 77 + k), 1, 48.0)[0]*1.0e-5 for k in range(4)], axis=1)
    return uv, grad, ghi, sp

# ------------------------------------------------------------------ EEZ boundary
def _rings(gj):
    """All coordinate rings/lines (lon,lat arrays) from a GeoJSON dict."""
    out = []
    def walk(g):
        t = g.get("type")
        if t == "FeatureCollection": [walk(f) for f in g["features"]]
        elif t == "Feature": walk(g["geometry"])
        elif t == "GeometryCollection": [walk(x) for x in g["geometries"]]
        elif t == "LineString": out.append(np.array(g["coordinates"])[:, :2])
        elif t == "MultiLineString": [out.append(np.array(c)[:, :2]) for c in g["coordinates"]]
        elif t == "Polygon": [out.append(np.array(c)[:, :2]) for c in g["coordinates"]]
        elif t == "MultiPolygon": [out.append(np.array(c)[:, :2]) for p in g["coordinates"] for c in p]
    walk(gj); return out
def load_eez(path, lat_min=8.5, lat_max=11.5, step=0.05, side="west"):
    """EEZ boundary -> border polyline in sim metres. CSV (lat,lon) = already the segment to guard. GeoJSON (line or polygon, e.g. converted marineregions.org
    World_EEZ) = for each latitude row take the %s-most crossing of the boundary with that row inside [lon 66, 78], i.e. the outer limit seen from Lakshadweep.""" % side
    if path.lower().endswith((".geojson", ".json")):
        rings = _rings(json.load(open(path))); rows = []
        for lat in np.arange(lat_min, lat_max + 1e-9, step):
            xs = []
            for R in rings:
                lo, la = R[:, 0], R[:, 1]
                for i in range(len(R) - 1):
                    if (la[i] - lat)*(la[i + 1] - lat) <= 0 and la[i] != la[i + 1]:
                        t = (lat - la[i])/(la[i + 1] - la[i]); x = lo[i] + t*(lo[i + 1] - lo[i])
                        if 66.0 <= x <= 78.0: xs.append(x)
            if xs: rows.append((lat, min(xs) if side == "west" else max(xs)))
        if len(rows) < 3: raise ValueError("EEZ file has no boundary crossing between lat %.1f and %.1f lon 66-78" % (lat_min, lat_max))
        la, lo = np.array(rows).T
    else:
        a = np.array([[float(r["lat"]), float(r["lon"])] for r in csv.DictReader(open(path))]); a = a[np.argsort(a[:, 0])]; la, lo = a[:, 0], a[:, 1]
    P = xy(la, lo).T; keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e3]; return P[keep]

# ------------------------------------------------------------------ AIS tracks
TYPE_MAP = {"cargo": "cargo", "tanker": "cargo", "bulk": "cargo", "container": "cargo", "fishing": "fish", "fish": "fish", "passenger": "kochi",
            "other": "kochi", "tug": "kochi", "kochi": "kochi", "unknown": "intruder", "dark": "intruder", "intruder": "intruder", "sar": "intruder"}
def load_ais(path, step_min=15, t0=None, max_gap_min=180):
    """CSV mmsi,time_utc,lat,lon,type,dark  ->  (types[NV], ais_flag[NV], tracks[T, NV, 2] sim metres (NaN = not present)). Positions are linearly interpolated
    on a regular grid of step_min minutes; a vessel is absent when the gap between reports exceeds max_gap_min. dark=1 rows are ships without AIS
    (SAR/radar detections): they keep their own track and are flagged non-AIS."""
    import datetime as dt
    rows = {}
    for r in csv.DictReader(open(path)):
        try:
            t = dt.datetime.fromisoformat(r["time_utc"].replace("Z", "").replace(" ", "T")).timestamp()
            rows.setdefault(r["mmsi"], []).append((t, float(r["lat"]), float(r["lon"]), (r.get("type") or "other").strip().lower(), int(float(r.get("dark") or 0))))
        except (ValueError, KeyError): continue
    if not rows: raise ValueError("AIS file has no valid rows (need columns mmsi,time_utc,lat,lon,type,dark)")
    allt = [x[0] for v in rows.values() for x in v]; t0 = min(allt) if t0 is None else t0; T = int((max(allt) - t0)/(step_min*60)) + 1; grid = t0 + np.arange(T)*step_min*60.0
    ids = list(rows); tr = np.full((T, len(ids), 2), np.nan); typ = []; dark = []
    for k, i in enumerate(ids):
        a = np.array(sorted(rows[i]))[:, :3] if False else sorted(rows[i]); t = np.array([x[0] for x in a]); la = np.array([x[1] for x in a]); lo = np.array([x[2] for x in a])
        typ.append(TYPE_MAP.get(a[-1][3], "kochi")); dark.append(bool(a[-1][4])); mg = 720 if a[-1][4] else max_gap_min
        if len(t) == 1: j = int((t[0] - t0)/(step_min*60)); tr[j, k] = xy(la[0], lo[0]); continue
        inr = (grid >= t[0]) & (grid <= t[-1]); idx = np.searchsorted(t, grid[inr]); idx = np.clip(idx, 1, len(t) - 1); gap = t[idx] - t[idx - 1]
        px = np.interp(grid[inr], t, xy(la, lo)[0]); py = np.interp(grid[inr], t, xy(la, lo)[1]); ok = gap <= mg*60
        tmp = np.c_[px, py]; tmp[~ok] = np.nan; tr[inr, k] = tmp
    typ = np.array(typ); dark = np.array(dark); typ[dark] = "intruder"
    return typ, ~dark, tr
