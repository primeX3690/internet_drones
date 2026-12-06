"""Phase 5 swarm sim: wind-aware return, anchors/gateway options, coast ditch / turn-away zone."""
import numpy as np, json, sys, time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from fastsim import power_table, H
from siteconf import *
from swarm_cov import (build_forcing, STATIONS, GRID, COAST_LIM, GATEWAY, R_DD, R_SENS, R_ACCESS)
hz = lambda h1, h2: 3.57*(np.sqrt(h1)+np.sqrt(h2))*1e3          # radio horizon (m), heights in m

def tables(ac, Pcap):
    V, P, _, _ = power_table(ac); f = np.isfinite(P); V, P = V[f], P[f]; i = np.argmin(P)
    hi = np.where((P <= Pcap) & (np.arange(len(P)) >= i))[0]; return V, P, float(V[i]), float(V[hi[-1]])

def run_year(ac, seed, stress, anchors_n=5, anchor_batt_x=1.5, buoys=((35e3, 150e3),), tower_h=60.0, gmax=8.0,
             ret_mode="plain", dV=2.5, coast_mode="pin", recover_h=72, dt_sub=4, real_csv=None, real_year=0, bias_m=0.0, keep_pos=False):
    n = len(STATIONS)
    if real_csv:
        from real_forcing import forcing_year; uv, grad, ghi, wc = forcing_year(real_csv, real_year, n, seed)
    else: uv, grad, ghi, wc = build_forcing(seed, stress, n)
    col0 = np.where(STATIONS[:, 0] < 50e3)[0]; order = col0[np.argsort(np.abs(STATIONS[col0, 1] - 150e3))]
    isA = np.zeros(n, bool); isA[order[:anchors_n]] = True
    acA = airframe(ac.span, ac.AR, ac.batt_kg*anchor_batt_x) if anchors_n else ac
    V1, P1, Vmp1, Vc1 = tables(ac, 300.0); V2, P2, Vmp2, Vc2 = tables(acA, 500.0)
    Vmp = np.where(isA, Vmp2, Vmp1); Vcap = np.where(isA, Vc2, Vc1); Pcap = np.where(isA, 500.0, 300.0)
    cap = np.where(isA, acA.batt_wh, ac.batt_wh); eco_th = np.where(isA, 0.15, 0.30)
    E = 0.9*cap; pos = STATIONS.copy(); dead = np.zeros(n, bool); ditched = np.zeros(n, bool); ditch_until = np.zeros(n)
    hotel = ac.hotel_w; p_sol = ghi*ac.solar_area*ac.solar_eff*0.90; dt = 3600.0/dt_sub
    B = np.array(buoys, float).reshape(-1, 2); nb = len(B); R_GW = hz(tower_h, 100.0); R_BD = hz(10.0, 100.0); R_BB = hz(10.0, 10.0); R_GB = hz(tower_h, 10.0)
    al = np.zeros(H); cov = {k: np.zeros(H) for k in R_SENS}; conn = np.zeros(H); svc = np.zeros(H); dist_h = np.zeros(H)
    PH = np.zeros((H, n, 2), np.float32) if keep_pos else None; AH = np.zeros((H, n), bool) if keep_pos else None
    clamp = 0; Eret = 0.0; Etot = 0.0; ditch_events = 0; ditch_dh = 0; doy = (np.arange(H)//24) % 365 + 1
    for i in range(H):
        Wc = uv[i]; Pacc = np.zeros(n); Pret = np.zeros(n)
        # ditch recovery (boat recovers and relaunches the drone with 90% battery)
        rec = ditched & (i >= ditch_until)
        if rec.any(): ditched[rec] = False; dead[rec] = False; E = np.where(rec, 0.9*cap, E)
        for s in range(dt_sub):
            rel = np.clip(pos - 150e3, -200e3, 200e3)
            dW = np.stack([grad[i,0]*rel[:,0] + grad[i,1]*rel[:,1], grad[i,2]*rel[:,0] + grad[i,3]*rel[:,1]], axis=1)
            W = Wc[None, :] + np.clip(dW, -3.0, 3.0)
            tgt = STATIONS + (np.where(~isA, bias_m, 0.0)[:, None]*np.array([[1.0, 0.0]]) if (bias_m and 152 <= doy[i] <= 273) else 0.0)
            d = tgt - pos; dist = np.linalg.norm(d, axis=1) + 1e-9
            soc = E/cap; eco = soc < eco_th
            gm = np.where(isA, 2*gmax, gmax)
            if ret_mode == "wa": gm = gm*np.clip((soc - 0.30)/0.35, 0.0, 1.0)      # return effort scales with battery
            gdes = d/dist[:, None]*np.minimum(dist/1800.0, gm)[:, None]
            areq = gdes - W; Vreq = np.linalg.norm(areq, axis=1) + 1e-9
            near = dist < 3e3
            Vwant = np.where(near, Vreq + 1.5, Vreq)
            Vuse = np.clip(Vwant, Vmp, Vcap)
            giveup = eco.copy()
            if ret_mode == "wa": giveup |= (Vwant > Vmp + dV)                         # do not fight the wind: ride it out at minimum power
            areq = np.where(giveup[:, None], -W, areq); Vuse = np.where(giveup, Vmp, Vuse)
            if coast_mode == "turnaway":                                              # cancel shoreward drift within 45 km, move along the coast instead
                ta = (pos[:, 0] < 45e3) & (W[:, 0] < 0) & (~dead) & (~ditched) & (~eco | isA)
                Vt = np.clip(np.abs(W[:, 0]) + 1.0, Vmp, Vcap); sy = np.where(d[:, 1] >= 0, 1.0, -1.0)
                ay = np.sqrt(np.maximum(Vt**2 - W[:, 0]**2, 0.0))*sy
                areq_ta = np.stack([-W[:, 0], ay], axis=1)
                areq = np.where(ta[:, None], areq_ta, areq); Vuse = np.where(ta, Vt, Vuse)
            dirv = areq/(np.linalg.norm(areq, axis=1)[:, None] + 1e-9)
            off = dead | ditched
            ground = np.where(off[:, None], 0.03*W, Vuse[:, None]*dirv + W)
            pos = pos + ground*dt
            cl = pos[:, 0] < COAST_LIM
            if cl.any():
                pos[cl, 0] = COAST_LIM
                if coast_mode == "pin": clamp += int(cl.sum())
                else:
                    nd_ = cl & ~ditched
                    if nd_.any(): ditched[nd_] = True; ditch_until[nd_] = i + recover_h; ditch_events += int(nd_.sum())
            Pp = np.where(isA, np.interp(Vuse, V2, P2), np.interp(Vuse, V1, P1))
            if coast_mode == "pin": Pp = np.where(cl, Pcap, Pp)
            Pp = np.where(off | ditched, 0.0, Pp)
            Pacc += Pp/dt_sub; Pret += np.where(dist > 5e3, Pp, 0.0)/dt_sub
        off = dead | ditched; ditch_dh += int(ditched.sum())
        load = Pacc + np.where(off, 0.3*hotel, hotel); net = p_sol[:, i] - load
        E = np.minimum(E + np.where(net > 0, 0.95*net, net), cap)
        nd = E < 0.10*cap; E = np.where(nd, 0.10*cap, E); dead = np.where(nd, True, np.where(E > 0.25*cap, False, dead))
        Eret += Pret.sum(); Etot += Pacc.sum(); alive = ~(dead | ditched); al[i] = alive.mean()
        if keep_pos: PH[i] = pos; AH[i] = alive
        if alive.any():
            D2 = ((GRID[:, None, :] - pos[None, alive, :])**2).sum(2).min(1)
            for k, r in R_SENS.items(): cov[k][i] = (D2 <= r*r).mean()
        P_all = np.vstack([GATEWAY[None, :], pos, B]); m = len(P_all); alv = np.concatenate([[True], alive, np.ones(nb, bool)])
        dd = np.linalg.norm(P_all[:, None, :] - P_all[None, :, :], axis=2)
        A = np.zeros((m, m), bool); dr = slice(1, 1+n); bu = slice(1+n, m)
        A[dr, dr] = dd[dr, dr] <= R_DD; A[0, dr] = dd[0, dr] <= R_GW; A[dr, 0] = A[0, dr]
        A[bu, dr] = dd[bu, dr] <= R_BD; A[dr, bu] = A[bu, dr].T
        if nb:
            A[bu, bu] = dd[bu, bu] <= R_BB; A[0, bu] = dd[0, bu] <= R_GB; A[bu, 0] = A[0, bu]
        A &= alv[:, None] & alv[None, :]; np.fill_diagonal(A, False)
        _, lab = connected_components(csr_matrix(A), directed=False)
        c = (lab == lab[0]) & alv; cd = c[1:1+n]; conn[i] = cd.sum()/n
        if cd.any():
            D2c = ((GRID[:, None, :] - pos[None, cd, :])**2).sum(2).min(1); svc[i] = (D2c <= R_ACCESS**2).mean()
        dist_h[i] = np.linalg.norm(STATIONS - pos, axis=1).mean()/1e3
    r = dict(aloft=float(al.mean()), shore_link=float((conn > 0).mean()), conn_frac=float(conn.mean()), svc_area=float(svc.mean()),
             off_mean=float(dist_h.mean()), off_p95=float(np.percentile(dist_h, 95)), ret_share=float(Eret/Etot),
             coast_clamp_h=float(clamp/dt_sub), ditch_events=int(ditch_events), ditched_drone_hours=int(ditch_dh),
             mass=float(ac.mass), anchor_mass=float(acA.mass))
    for k in R_SENS: r["cov_"+k] = float(cov[k].mean())
    if keep_pos: r["_pos"] = PH; r["_alive"] = AH
    return r

def batch(tag, exps, stress_seeds=(600, 601), base_seeds=(602,)):
    rows = []; t0 = time.time()
    for e in exps:
        ac = airframe(e["span"], 18, e["batt"])
        for scen, seeds in (("stress", stress_seeds), ("base", base_seeds)):
            for sd in seeds:
                r = run_year(ac, sd, scen == "stress", **e.get("kw", {})); r.update(name=e["name"], scenario=scen, seed=sd, span=e["span"], batt=e["batt"], kw=e.get("kw", {}))
                rows.append(r); json.dump(rows, open(f"cov3_{tag}.json", "w"), indent=1)
                print(e["name"], scen, sd, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, round(time.time()-t0), "s", flush=True)
STAGES = {
 "ret": [dict(name="R0 plain gmax8", span=12, batt=14, kw=dict(ret_mode="plain", gmax=8.0)),
         dict(name="R1 wind-aware dV=5 gmax8", span=12, batt=14, kw=dict(ret_mode="wa", dV=5.0, gmax=8.0)),
         dict(name="R2 wind-aware dV=8 gmax4", span=12, batt=14, kw=dict(ret_mode="wa", dV=8.0, gmax=4.0)),
         dict(name="R3 plain gmax3", span=12, batt=14, kw=dict(ret_mode="plain", gmax=3.0))],
}
CHAIN = ((35e3, 150e3), (57e3, 150e3))
STAGES["anc"] = [dict(name="A0 no anchors, 1 buoy", span=12, batt=14, kw=dict(anchors_n=0)),
                 dict(name="A1 3 anchors x1.5", span=12, batt=14, kw=dict(anchors_n=3, anchor_batt_x=1.5)),
                 dict(name="A2 5 anchors x1.0", span=12, batt=14, kw=dict(anchors_n=5, anchor_batt_x=1.0)),
                 dict(name="A4 5 anchors x2.0", span=12, batt=14, kw=dict(anchors_n=5, anchor_batt_x=2.0)),
                 dict(name="G1 no anchors, 100 m tower + 2-buoy chain", span=12, batt=14, kw=dict(anchors_n=0, tower_h=100.0, buoys=CHAIN)),
                 dict(name="G2 5 anchors x1.5 + 100 m tower + 2-buoy chain", span=12, batt=14, kw=dict(anchors_n=5, tower_h=100.0, buoys=CHAIN))]
STAGES["bias"] = [dict(name="B1 monsoon offshore shift 80 km (anchors stay)", span=12, batt=14, kw=dict(bias_m=80e3)),
                  dict(name="B2 monsoon offshore shift 140 km (anchors stay)", span=12, batt=14, kw=dict(bias_m=140e3))]
STAGES["coast"] = [dict(name="C1 ditch + 72 h boat recovery", span=12, batt=14, kw=dict(coast_mode="ditch")),
                   dict(name="C2 turn-away (hold offshore X) + ditch", span=12, batt=14, kw=dict(coast_mode="turnaway"))]
if __name__ == "__main__":
    st = sys.argv[1]; batch(st, STAGES[st], base_seeds=(() if st == "anc" else (602,)))
