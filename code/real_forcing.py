"""Real-data forcing for swarm_cov2.run_year: reads the CSV from download_era5.py (or the synthetic CSV with the same columns)."""
import csv, numpy as np
from fastsim import _ar1, H
def load(path):
    t, sp, dr, sw = [], [], [], []
    for r in csv.DictReader(open(path)):
        sp.append(float(r.get("wind_speed_100m") or r.get("wind_speed_100m_ms"))); dr.append(float(r.get("wind_direction_100m") or r.get("wind_from_deg")))
        sw.append(float(r.get("shortwave_radiation") or r.get("ghi_Wm2_cloudy")))
    return np.array(sp), np.array(dr), np.array(sw)
def n_years(path): return len(load(path)[0]) // 8760
def forcing_year(path, year_idx, n=30, seed=0):
    sp, dr, sw = load(path); a, b = year_idx*8760, (year_idx+1)*8760
    sp, dr, sw = sp[a:b], dr[a:b], sw[a:b]; th = np.radians(dr)
    uv = np.c_[sp*np.sin(th), -sp*np.cos(th)]          # sim frame: X offshore (west), Y north; dr = direction wind blows FROM
    rng = np.random.default_rng(seed)
    ghi = 0.9*sw[None, :] + 0.1*sw[None, :]*np.clip(1+0.3*_ar1(rng, n, 12.0), 0.2, 1.5)
    grad = np.stack([_ar1(np.random.default_rng(seed+77+k), 1, 48.0)[0]*1.0e-5 for k in range(4)], axis=1)
    return uv, grad, ghi, sp
