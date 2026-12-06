"""Coverage + service-continuity swarm simulation, Southern Arabian Sea, 9.5N.
Frame: X = offshore distance from coast (m), Y = alongshore north (m). Coast at X=0 (land at X<0). Geographic east = -X.
Synthetic wind field (speed from Weibull AR1, direction from monsoon climatology + noise, spatial gradients)."""
import numpy as np, json, sys, time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from fastsim import forcing, H, power_table, _ar1
from siteconf import *

COAST_LIM = 20e3
GATEWAY = np.array([0.0, 150e3]); R_GW = 63e3          # 60 m tower + 100 m drone horizon
R_DD = 66.6e3                                          # 900 MHz, 1 MHz BW, 30 dBm, 5 dBi omni, 10 dB fade margin
R_SENS = {"AIS/ELINT 50km": 50e3, "EO/radar 25km": 25e3}
R_ACCESS = 20e3                                        # user access radius around a connected drone
XS = np.arange(40e3, 291e3, 50e3); YS = np.arange(50e3, 251e3, 50e3)
STATIONS = np.array([[x, y] for x in XS for y in YS])  # 6x5 = 30 drones
gx, gy = np.meshgrid(np.linspace(5e3, 295e3, 30), np.linspace(5e3, 295e3, 30)); GRID = np.c_[gx.ravel(), gy.ravel()]

def wind_dir_series(seed):
    rng = np.random.default_rng(seed + 999); t = np.arange(H); doy = (t // 24) % 365 + 1
    wsw = np.clip(np.cos(2*np.pi*(doy-200)/365), 0, None)**0.6; wne = np.clip(np.cos(2*np.pi*(doy-15)/365), 0, None)**0.6
    swto = np.array([np.sin(np.radians(60)), np.cos(np.radians(60))])      # toward ENE (east,north)
    m = wsw[:, None]*swto + wne[:, None]*(-swto); amp = np.clip(np.linalg.norm(m, axis=1), 0, 1)
    base = np.arctan2(m[:, 0], m[:, 1]); z = _ar1(rng, 1, 36.0)[0]
    ang = base + np.radians(25 + 65*(1-amp)) * z
    east, north = np.sin(ang), np.cos(ang)
    return np.c_[-east, north]                                              # (uX, vY) unit vectors

def build_forcing(seed, stress, n):
    w, g = forcing(n, seed, stress); wc = w[0]; ghi = 0.8*g[0][None, :] + 0.2*g
    uv = wind_dir_series(seed) * wc[:, None]
    grad = np.stack([_ar1(np.random.default_rng(seed+77+k), 1, 48.0)[0] * 1.0e-5 for k in range(4)], axis=1)  # du/dX du/dY dv/dX dv/dY (1/s)
    return uv, grad, ghi, wc

def run_year(ac, seed, stress, policy, N=None, dt_sub=4, Pcap=300.0, gmax=4.0, bias_m=80e3, keep_ts=False):
    n = len(STATIONS); uv, grad, ghi, wc = build_forcing(seed, stress, n)
    V, P, Vmp, Pmin = power_table(ac); fin = np.isfinite(P); V, P = V[fin], P[fin]; imin = np.argmin(P)
    hi = np.where((P <= Pcap) & (np.arange(len(P)) >= imin))[0]; Vcap = float(V[hi[-1]]); Vmp = float(V[imin])
    cap = ac.batt_wh; E = np.full(n, 0.9*cap); pos = STATIONS.copy(); dead = np.zeros(n, bool)
    p_sol = ghi * ac.solar_area * ac.solar_eff * 0.90
    dt = 3600.0/dt_sub; doy = (np.arange(H)//24) % 365 + 1
    out = dict(alive=np.zeros(H), cov={k: np.zeros(H) for k in R_SENS}, conn=np.zeros(H), svc=np.zeros(H), dist=np.zeros(H), clamp=0, E_ret=0.0, E_tot=0.0)
    ts_pos = [] if keep_ts else None
    for i in range(H):
        monsoon = 152 <= doy[i] <= 273
        tgt = STATIONS + (np.array([bias_m, 0.0]) if (policy == "C" and monsoon) else 0.0)
        Wc = uv[i]; Pacc = np.zeros(n); Pret = np.zeros(n)
        for s in range(dt_sub):
            rel = np.clip(pos - 150e3, -200e3, 200e3)           # bounded: gradient field only defined over the ~400 km domain
            dW = np.stack([grad[i,0]*rel[:,0] + grad[i,1]*rel[:,1], grad[i,2]*rel[:,0] + grad[i,3]*rel[:,1]], axis=1)
            W = Wc[None, :] + np.clip(dW, -3.0, 3.0)
            Wm = np.linalg.norm(W, axis=1) + 1e-9
            d = tgt - pos; dist = np.linalg.norm(d, axis=1) + 1e-9
            if policy == "A": gdes = np.zeros_like(d)
            else: gdes = d/dist[:, None] * np.minimum(dist/1800.0, gmax)[:, None]
            areq = gdes - W; Vreq = np.linalg.norm(areq, axis=1) + 1e-9
            near = dist < 3e3
            Vuse = np.clip(np.where(near | (policy == "A"), Vreq + 1.5, Vreq), Vmp, Vcap)
            soc = E/cap; eco = soc < 0.30
            areq = np.where(eco[:, None], -W, areq); Vuse = np.where(eco, Vmp, Vuse)
            dirv = areq/(np.linalg.norm(areq, axis=1)[:, None] + 1e-9)
            ground = Vuse[:, None]*dirv + W
            ground = np.where(dead[:, None], 0.03*W, ground)
            pos = pos + ground*dt
            cl = pos[:, 0] < COAST_LIM
            if cl.any(): pos[cl, 0] = COAST_LIM; out["clamp"] += int(cl.sum())
            Pp = np.interp(Vuse, V, P); Pp = np.where(cl, Pcap, Pp); Pp = np.where(dead, 0.0, Pp)
            Pacc += Pp/dt_sub; Pret += np.where(dist > 5e3, Pp, 0.0)/dt_sub
        load = Pacc + np.where(dead, 0.3*ac.hotel_w, ac.hotel_w)
        net = p_sol[:, i] - load
        E = np.minimum(E + np.where(net > 0, 0.95*net, net), cap)
        newdead = E < 0.10*cap; E = np.where(newdead, 0.10*cap, E); dead = np.where(newdead, True, np.where(E > 0.25*cap, False, dead))
        out["E_ret"] += Pret.sum(); out["E_tot"] += Pacc.sum()
        alive = ~dead; out["alive"][i] = alive.mean()
        # coverage
        if alive.any():
            D2 = ((GRID[:, None, :] - pos[None, alive, :])**2).sum(2).min(1)
            for k, r in R_SENS.items(): out["cov"][k][i] = (D2 <= r*r).mean()
        # network
        P_all = np.vstack([GATEWAY[None, :], pos]); alv = np.r_[True, alive]
        dd = np.linalg.norm(P_all[:, None, :] - P_all[None, :, :], axis=2)
        A = (dd <= R_DD) & alv[:, None] & alv[None, :]; A[0, :] = (dd[0] <= R_GW) & alv; A[:, 0] = A[0, :]; np.fill_diagonal(A, False)
        _, lab = connected_components(csr_matrix(A), directed=False)
        conn = (lab == lab[0]) & alv; conn[0] = False
        out["conn"][i] = conn[1:].sum()/n
        if conn[1:].any():
            D2c = ((GRID[:, None, :] - pos[None, conn[1:], :])**2).sum(2).min(1); out["svc"][i] = (D2c <= R_ACCESS**2).mean()
        out["dist"][i] = np.linalg.norm(STATIONS - pos, axis=1).mean()/1e3
        if keep_ts and i % 6 == 0: ts_pos.append(pos.copy())
    res = dict(aloft=float(out["alive"].mean()),
               any_service=float((out["conn"] > 0).mean()), conn_frac_mean=float(out["conn"].mean()),
               svc_area_mean=float(out["svc"].mean()), svc_area_ge50=float((out["svc"] >= 0.5).mean()),
               mean_offstation_km=float(out["dist"].mean()), p95_offstation_km=float(np.percentile(out["dist"], 95)),
               return_energy_share=float(out["E_ret"]/out["E_tot"]), coast_clamp_dh=int(out["clamp"]/dt_sub))
    for k in R_SENS: res["cov_"+k] = float(out["cov"][k].mean()); res["cov_ge80_"+k] = float((out["cov"][k] >= 0.8).mean())
    if keep_ts: res["_ts"] = dict(alive=out["alive"], cov=out["cov"]["AIS/ELINT 50km"], conn=out["conn"], svc=out["svc"], dist=out["dist"])
    return res

if __name__ == "__main__":
    pol = sys.argv[1]; years = int(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else pol
    sp, AR_, B_ = (float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (12.0, 18.0, 14.0)
    ac = airframe(sp, AR_, B_); rows = []; t0 = time.time()
    for scen in ("base", "stress"):
        for y in range(years):
            r = run_year(ac, 500 + y, scen == "stress", pol); r.update(policy=pol, scenario=scen, year=y, span=sp, AR=AR_, batt_kg=B_, mass=ac.mass); rows.append(r)
            print(pol, scen, y, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, round(time.time()-t0), "s", flush=True)
            json.dump(rows, open(f"cov_{tag}.json", "w"), indent=1)
