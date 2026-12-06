"""Phase 4 coverage/service sim: anchors, relay buoy, return speed, coast rule."""
import numpy as np, json, sys, time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from fastsim import power_table, H
from siteconf import *
from swarm_cov import (build_forcing, STATIONS, GRID, COAST_LIM, GATEWAY, R_GW, R_DD, R_SENS, R_ACCESS)
BUOY = np.array([35e3, 150e3]); R_BD = 47e3; R_GB = 39e3          # 10 m mast buoy: horizon 47 km to a 100 m drone; 39 km to 60 m shore tower
ANCHOR = STATIONS[:, 0] < 50e3                                    # first column (5 drones) near the gateway

def tables(ac, Pcap):
    V, P, Vmp, Pmin = power_table(ac); f = np.isfinite(P); V, P = V[f], P[f]; i = np.argmin(P)
    hi = np.where((P <= Pcap) & (np.arange(len(P)) >= i))[0]
    return V, P, float(V[i]), float(V[hi[-1]])

def run_year(ac, seed, stress, anchors=False, buoy=False, gmax=4.0, coast_rule=False, dt_sub=4, anchor_batt_x=1.5, real_csv=None, real_year=0):
    n = len(STATIONS)
    if real_csv:
        from real_forcing import forcing_year; uv, grad, ghi, wc = forcing_year(real_csv, real_year, n, seed)
    else: uv, grad, ghi, wc = build_forcing(seed, stress, n)
    acA = airframe(ac.span, ac.AR, ac.batt_kg * anchor_batt_x) if anchors else ac
    V1, P1, Vmp1, Vc1 = tables(ac, 300.0); V2, P2, Vmp2, Vc2 = tables(acA, 500.0)
    isA = ANCHOR if anchors else np.zeros(n, bool)
    Vmp = np.where(isA, Vmp2, Vmp1); Vcap = np.where(isA, Vc2, Vc1); Pcap = np.where(isA, 500.0, 300.0)
    cap = np.where(isA, acA.batt_wh, ac.batt_wh); eco_th = np.where(isA, 0.15, 0.30)
    E = 0.9*cap; pos = STATIONS.copy(); dead = np.zeros(n, bool); hotel = ac.hotel_w
    p_sol = ghi * ac.solar_area * ac.solar_eff * 0.90
    dt = 3600.0/dt_sub; doy = (np.arange(H)//24) % 365 + 1
    al = np.zeros(H); cov = {k: np.zeros(H) for k in R_SENS}; conn = np.zeros(H); svc = np.zeros(H); dist_h = np.zeros(H)
    clamp = 0; Eret = 0.0; Etot = 0.0
    for i in range(H):
        Wc = uv[i]; Pacc = np.zeros(n); Pret = np.zeros(n)
        for s in range(dt_sub):
            rel = np.clip(pos - 150e3, -200e3, 200e3)
            dW = np.stack([grad[i,0]*rel[:,0] + grad[i,1]*rel[:,1], grad[i,2]*rel[:,0] + grad[i,3]*rel[:,1]], axis=1)
            W = Wc[None, :] + np.clip(dW, -3.0, 3.0)
            d = STATIONS - pos; dist = np.linalg.norm(d, axis=1) + 1e-9
            gdes = d/dist[:, None] * np.minimum(dist/1800.0, np.where(isA, 2*gmax, gmax))[:, None]
            areq = gdes - W; Vreq = np.linalg.norm(areq, axis=1) + 1e-9
            Vuse = np.clip(np.where(dist < 3e3, Vreq + 1.5, Vreq), Vmp, Vcap)
            eco = (E/cap) < eco_th
            areq = np.where(eco[:, None], -W, areq); Vuse = np.where(eco, Vmp, Vuse)
            if coast_rule:                                     # coast-guard mode: <60 km offshore with shoreward wind -> fly upwind at max airspeed
                cg = (pos[:, 0] < 60e3) & (W[:, 0] < 0) & (~dead) & (~eco | isA)
                areq = np.where(cg[:, None], -W, areq); Vuse = np.where(cg, Vcap, Vuse)
            dirv = areq/(np.linalg.norm(areq, axis=1)[:, None] + 1e-9)
            ground = np.where(dead[:, None], 0.03*W, Vuse[:, None]*dirv + W)
            pos = pos + ground*dt
            cl = pos[:, 0] < COAST_LIM
            if cl.any(): pos[cl, 0] = COAST_LIM; clamp += int(cl.sum())
            Pp = np.where(isA, np.interp(Vuse, V2, P2), np.interp(Vuse, V1, P1)); Pp = np.where(cl, Pcap, Pp); Pp = np.where(dead, 0.0, Pp)
            Pacc += Pp/dt_sub; Pret += np.where(dist > 5e3, Pp, 0.0)/dt_sub
        load = Pacc + np.where(dead, 0.3*hotel, hotel); net = p_sol[:, i] - load
        E = np.minimum(E + np.where(net > 0, 0.95*net, net), cap)
        nd = E < 0.10*cap; E = np.where(nd, 0.10*cap, E); dead = np.where(nd, True, np.where(E > 0.25*cap, False, dead))
        Eret += Pret.sum(); Etot += Pacc.sum(); alive = ~dead; al[i] = alive.mean()
        if alive.any():
            D2 = ((GRID[:, None, :] - pos[None, alive, :])**2).sum(2).min(1)
            for k, r in R_SENS.items(): cov[k][i] = (D2 <= r*r).mean()
        nodes = [GATEWAY[None, :], pos] + ([BUOY[None, :]] if buoy else []); P_all = np.vstack(nodes); m = len(P_all)
        alv = np.concatenate([np.array([True]), alive, np.array([True] if buoy else [], dtype=bool)]).astype(bool)
        dd = np.linalg.norm(P_all[:, None, :] - P_all[None, :, :], axis=2)
        A = (dd <= R_DD) & alv[:, None] & alv[None, :]
        A[0, :] = (dd[0] <= R_GW) & alv; A[:, 0] = A[0, :]
        if buoy:
            b = m - 1; A[b, :] = (dd[b] <= R_BD) & alv; A[:, b] = A[b, :]; A[b, 0] = A[0, b] = dd[0, b] <= R_GB
        np.fill_diagonal(A, False)
        _, lab = connected_components(csr_matrix(A), directed=False)
        c = (lab == lab[0]) & alv; cd = c[1:1+n]
        conn[i] = cd.sum()/n
        if cd.any():
            D2c = ((GRID[:, None, :] - pos[None, cd, :])**2).sum(2).min(1); svc[i] = (D2c <= R_ACCESS**2).mean()
        dist_h[i] = np.linalg.norm(STATIONS - pos, axis=1).mean()/1e3
    r = dict(aloft=float(al.mean()), any_service=float((conn > 0).mean()), conn_frac=float(conn.mean()), svc_area=float(svc.mean()),
             off_mean=float(dist_h.mean()), off_p95=float(np.percentile(dist_h, 95)), ret_share=float(Eret/Etot), coast_clamp_h=float(clamp/dt_sub),
             mass=float(ac.mass), anchor_mass=float(acA.mass))
    for k in R_SENS: r["cov_"+k] = float(cov[k].mean())
    return r

VARIANTS = {"V0 baseline return (4 m/s)": dict(),
            "V1 + relay buoy": dict(buoy=True),
            "V2 + anchor drones": dict(anchors=True),
            "V3 anchors + buoy + fast return (8 m/s)": dict(anchors=True, buoy=True, gmax=8.0),
            "V4 V3 + coast-guard rule": dict(anchors=True, buoy=True, gmax=8.0, coast_rule=True)}
if __name__ == "__main__":
    tag = sys.argv[1]; names = [list(VARIANTS)[int(k)] for k in sys.argv[2].split(",")]; sp, AR_, B_ = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    ac = airframe(sp, AR_, B_); rows = []; t0 = time.time()
    for nm in names:
        for scen, yrs in (("stress", (600, 601)), ("base", (602,))):
            for y in yrs:
                r = run_year(ac, y, scen == "stress", **VARIANTS[nm]); r.update(variant=nm, scenario=scen, seed=y, span=sp, batt_kg=B_)
                rows.append(r); json.dump(rows, open(f"cov2_{tag}.json", "w"), indent=1)
                print(nm, scen, y, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, round(time.time()-t0), "s", flush=True)
