"""Smoke tests: sensors, radio, loaders, regression of the legacy model, and a v2 run with all three loaders."""
import numpy as np, theater as T, sensors as SN, radio_mac as RM, data_io as D
assert 40e3 < SN.ais_range("cargo") < 60e3 and 3e3 < SN.radar_range("fish", "lite") < 8e3 and 30e3 < SN.radar_range("fish", "maritime") < 45e3
rng = np.random.default_rng(0); P = np.array([[i*55e3, 0.] for i in range(6)]); hd = rng.uniform(0, 6.28, 6); par = np.array([-1, 0, 1, 2, 3, 4]); c = RM.RADIO2["R2"]
snr, d, phi = RM.link_matrix(P, hd, c, rng, fading=False, tx=30.0); cap = RM.edge_capacity(P, hd, par, np.arange(6), 1, c, snr, phi, d, tx=30.0); assert cap.sum() > 0
B = D.load_eez("../data/generated/eez_test_polygon.geojson"); assert abs(B[:, 0].min() - T._DEFAULT_BORDER[:, 0].min()) < 5e3
vt, vais, TR = D.load_ais("../data/generated/ais_synthetic_3d.csv"); assert len(vt) == 175
sp, dr, sw, cc = D.load_era5("../data/generated/era5_like_9.5N_72E.csv"); assert len(sp) == 87600
r = T.run_year(T.make_ac(12, 18, 14, "eoir", sector_antenna=False), 600, True, hours=450, dag=False); assert abs(r["aloft"] - 0.986) < 0.01, r["aloft"]
r = T.run_year(T.make_ac(12, 18, 14), 600, True, v2=True, eirp_cap=False, dock=True, coast_mode="standoff", hours=300, h0=3000, dag=False, era5="../data/generated/era5_like_9.5N_72E.csv", ais="../data/generated/ais_synthetic_3d.csv", eez="../data/generated/eez_test_polygon.geojson")
assert 0 < r["aloft"] <= 1; T.set_border(None); print("ALL TESTS PASSED")
