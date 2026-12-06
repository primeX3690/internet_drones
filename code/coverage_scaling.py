"""How many drones does area-wide open-sea internet need? Geometry only (hexagonal lattice, access radius from the link budget), independent of the 38-drone barrier.
python coverage_scaling.py -> ../results/coverage_scaling.json"""
import json, numpy as np
import theater as T, radio_mac as RM
pts = T.AREA_PTS; cell = 40e3**2; area_km2 = len(pts)*cell/1e6
def access_radius(tx, tx_user, gu, cfg=RM.RADIO2["R2"]):
    d = np.linspace(1e3, 90e3, 900); g = cfg["g"] - 1.5
    snr = np.minimum(tx + g + gu, tx_user + gu + g) - RM.fspl(d, cfg["access"]) - RM.NOISE(cfg["bw"]) - 6.0; ok = np.where(snr >= RM.MCS_SNR[0])[0]
    return min(float(d[ok[-1]]) if len(ok) else 1e3, float(T.hz(100.0, 5.0)))
def hex_fraction_for(N, R, rng):
    """Place N discs of radius R on a hex lattice of the minimal spacing that covers the region best, count covered points (lattice anchored at the region centre)."""
    x0, y0 = pts[:, 0].mean(), pts[:, 1].mean(); best = 0
    for s in np.linspace(0.8, 1.9, 23)*R:
        k = int(np.ceil(np.sqrt(N))) + 6; c = [(x0 + (i + 0.5*(j % 2))*s, y0 + j*s*np.sqrt(3)/2) for j in range(-k, k) for i in range(-k, k)]
        c = np.array(c); c = c[np.argsort(np.linalg.norm(c - np.array([x0, y0]), axis=1))][:N]
        cov = (np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=2).min(1) <= R).mean(); best = max(best, cov)
    return best
out = dict(open_sea_area_km2=area_km2, rows=[])
for name, tx, txu, gu in (("licence-exempt EIRP 36 dBm, omni user 5 dBi", RM.tx_power(RM.RADIO2["R2"], True), 31.0, 5.0), ("licensed 30 dBm, omni user 5 dBi", 30.0, 33.0, 5.0), ("licensed, ship panel 12 dBi", 30.0, 33.0, 12.0)):
    R = access_radius(tx, txu, gu); row = dict(case=name, access_radius_km=R/1e3, drones={})
    for target in (0.25, 0.5, 0.8, 0.95):
        for N in range(5, 400, 5):
            if hex_fraction_for(N, R, None) >= target: row["drones"][str(target)] = N; break
    out["rows"].append(row); print(name, "R=%.0f km" % (R/1e3), row["drones"])
json.dump(out, open("../results/coverage_scaling.json", "w"), indent=1); print("open-sea area beyond terrestrial coverage: %.0f km2" % area_km2)
