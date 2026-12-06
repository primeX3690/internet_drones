"""Integrated theatre simulation: Kerala coast + Lakshadweep, island/shore gateways with fibre backhaul, EEZ-arc border barrier layout,
flight + energy, multi-gateway routing with per-flow bandwidth sharing, directional-antenna pointing loss, store-and-forward,
leader election, DAG ledger, synthetic AIS traffic (cargo lanes, fishing, intruders) and border-crossing detection.
Frame: x east, y north in metres from (68.0E, 7.5N)."""
import numpy as np, json, sys, time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from fastsim import power_table, H
from siteconf import *
from swarm_cov import build_forcing
from dag_ledger import DAGLedger
import radio_mac as RM, sensors as SN, data_io as DIO
from dataclasses import replace

LAT0, LON0 = 7.5, 68.0
def xy(lat, lon): return np.array([(np.asarray(lon) - LON0)*109.8e3, (np.asarray(lat) - LAT0)*110.57e3])
ISL = {"Agatti": (10.857, 72.192), "Bangaram": (10.93, 72.29), "Kavaratti": (10.563, 72.637), "Kadmat": (11.22, 72.78), "Kiltan": (11.49, 73.0),
       "Chetlat": (11.69, 72.71), "Bitra": (11.59, 72.18), "Amini": (11.12, 72.73), "Androth": (10.82, 73.68), "Kalpeni": (10.08, 73.65), "Minicoy": (8.28, 73.05)}   # approximate
COAST = [(8.08, 77.55), (8.89, 76.6), (9.97, 76.25), (11.25, 75.77), (11.87, 75.37), (12.5, 74.9)]                                                          # approximate Kerala coast
CY = np.array([xy(a, b)[1] for a, b in COAST]); CX = np.array([xy(a, b)[0] for a, b in COAST])
def coast_x(y): return np.interp(y, CY, CX)
GW_ALL = {"Kochi": (9.93, 76.27, 60.0), "Agatti": (10.857, 72.192, 40.0), "Kavaratti": (10.563, 72.637, 40.0), "Minicoy": (8.28, 73.05, 40.0),
          "Androth": (10.82, 73.68, 40.0), "Kalpeni": (10.08, 73.65, 40.0)}                                                                             # lat, lon, tower height m (fibre backhaul: KLI cable 2x100 Gbps)
def eez_border():
    """Approximate 200 nm EEZ outer limit west of Lakshadweep: westernmost point of the union of 370.4 km circles around island and coast base points (pure numpy, no shapely)."""
    pts = np.array([xy(*v) for v in ISL.values()] + [xy(a, b) for a, b in COAST]); out = []; R = 370.4e3
    for lat in np.arange(8.5, 11.51, 0.05):
        y = xy(lat, 70)[1]; dy = np.abs(pts[:, 1] - y); ok = dy < R
        out.append((float((pts[ok, 0] - np.sqrt(R**2 - dy[ok]**2)).min()), y))
    return np.array(out)
BORDER = eez_border(); _bl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(BORDER, axis=0), axis=1))]; BORDER_LEN = _bl[-1]
def border_at(s): return np.c_[np.interp(s, _bl, BORDER[:, 0]), np.interp(s, _bl, BORDER[:, 1])]
BORDER_PTS = border_at(np.linspace(0, BORDER_LEN, 34))
def border_x(y): return np.interp(y, BORDER[:, 1], BORDER[:, 0])

def make_layout(kind, gw_names, spacing=55e3, relay=60e3):
    gws = np.array([xy(GW_ALL[g][0], GW_ALL[g][1]) for g in gw_names])
    nb = int(np.ceil(BORDER_LEN/spacing)) + 1; bar = border_at(np.linspace(0, BORDER_LEN, nb))
    st = [b for b in bar]
    for b in bar:                                             # relay chain from the nearest gateway to every barrier drone
        g = gws[np.argmin(np.linalg.norm(gws - b, axis=1))]; L = np.linalg.norm(b - g); m = int(np.ceil(L/relay))
        for k in range(1, m):
            p = g + (b - g)*k/m
            if all(np.linalg.norm(p - q) > 40e3 for q in st): st.append(p)
    st = np.array(st)
    if kind == "grid":                                        # same drone count as a rectangular block at 50 km spacing starting at the border
        N = len(st); rows = 4; cols = int(np.ceil(N/rows)); x0 = border_x(250e3) + 10e3; y0 = 150e3
        st = np.array([[x0 + c*50e3, y0 + r*50e3] for c in range(cols) for r in range(rows)])[:N]
    return st, gws, nb

_gx, _gy = np.meshgrid(np.arange(100e3, 800e3, 40e3), np.arange(20e3, 440e3, 40e3)); _p = np.c_[_gx.ravel(), _gy.ravel()]
_isl = np.array([xy(*v) for v in ISL.values()])
AREA_PTS = _p[(_p[:, 0] < coast_x(_p[:, 1]) - 40e3) & (np.linalg.norm(_p[:, None, :] - _isl[None, :, :], axis=2).min(1) > 30e3)]   # open-sea points beyond terrestrial coverage
RADIO = {"R1": dict(f=900.0, bw=1e6, g=5.0, point=False, access=900.0),
         "R2": dict(f=2400.0, bw=5e6, g=14.0, point=True, access=2400.0)}
def rate(d, f, bw, g, extra=0.0, tx=30.0, nf=6.0, margin=10.0, g2=None):
    g2 = g if g2 is None else g2
    fspl = 32.44 + 20*np.log10(f) + 20*np.log10(np.maximum(d/1000.0, 0.1))
    snr = tx + g + g2 - fspl - (-174 + 10*np.log10(bw) + nf) - margin - extra
    return np.where(snr > 3, bw*np.clip(0.6*np.log2(1 + 10**(snr/10)), 0, 4.0), 0.0)
def tables(ac, Pcap):
    V, P, _, _ = power_table(ac); f = np.isfinite(P); V, P = V[f], P[f]; i = np.argmin(P)
    hi = np.where((P <= Pcap) & (np.arange(len(P)) >= i))[0]; return V, P, float(V[i]), float(V[hi[-1]])
hz = lambda h1, h2: 3.57*(np.sqrt(h1) + np.sqrt(h2))*1e3

def vessels_init(rng):
    t = []; pos = []; vel = []
    kochi = xy(9.93, 76.27)
    for _ in range(40): pos.append([rng.uniform(0, 1060e3), 33e3 + rng.uniform(-8e3, 8e3)]); t.append("cargo")
    for _ in range(20): pos.append([rng.uniform(0, 600e3), rng.uniform(xy(9.0, 70)[1], xy(11.6, 70)[1])]); t.append("kochi")
    isl = np.array([xy(*v) for v in ISL.values()])
    for _ in range(100):
        if rng.random() < 0.6: y = rng.uniform(0, 450e3); pos.append([coast_x(y) - rng.uniform(20e3, 100e3), y])
        else: c = isl[rng.integers(len(isl))]; pos.append(c + rng.normal(0, 40e3, 2))
        t.append("fish")
    for _ in range(15): pos.append([rng.uniform(20e3, 70e3), rng.uniform(xy(8.8, 70)[1], xy(11.3, 70)[1])]); t.append("intruder")
    t = np.array(t); pos = np.array(pos); N = len(t)
    ais = np.where(t == "fish", rng.random(N) < 0.6, t != "intruder"); head = rng.uniform(0, 2*np.pi, N)
    head[t == "cargo"] = np.where(rng.random((t == "cargo").sum()) < 0.5, 0.0, np.pi); head[t == "kochi"] = 0.0
    spd = np.where(t == "fish", 3.0, np.where(t == "intruder", 3.0, 7.0)); return t, pos, ais, head, spd


_DEFAULT_BORDER = BORDER.copy()
def set_border(P=None):
    """Replace the guarded border polyline (sim metres, sorted by y). None restores the approximate 200 nm default."""
    global BORDER, _bl, BORDER_LEN, BORDER_PTS
    BORDER = (_DEFAULT_BORDER if P is None else np.asarray(P, float)).copy(); BORDER = BORDER[np.argsort(BORDER[:, 1])]
    _bl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(BORDER, axis=0), axis=1))]; BORDER_LEN = _bl[-1]; BORDER_PTS = border_at(np.linspace(0, BORDER_LEN, 34))
def coast_normal(y):
    """Unit vector pointing from sea toward the Kerala coast (land side) at alongshore position y."""
    sl = np.interp(y, 0.5*(CY[1:] + CY[:-1]), np.diff(CX)/np.diff(CY)); n = np.stack([np.ones_like(sl), -sl], axis=-1); return n/np.linalg.norm(n, axis=-1, keepdims=True)

PAYLOADS = {"eoir": dict(kg=0.0, w=0.0), "radar_lite": dict(kg=SN.RADAR["lite"]["mass_kg"], w=SN.RADAR["lite"]["avg_w"]),
            "radar_maritime": dict(kg=SN.RADAR["maritime"]["mass_kg"], w=SN.RADAR["maritime"]["avg_w"])}
def make_ac(span, AR, batt_kg, payload="eoir", sector_antenna=True, **over):
    """Airframe with payload variant: radar adds mass (fixed_kg) and average electrical load (hotel_w); the 8-sector switched-beam array adds 0.5 kg."""
    p = PAYLOADS[payload]; ac = airframe(span, AR, batt_kg, fixed_kg=3.0 + p["kg"] + (0.5 if sector_antenna else 0.0), **over)
    return replace(ac, hotel_w=ac.hotel_w + p["w"])
DOCK_DEFAULT = ("Agatti", "Kavaratti", "Minicoy", "Androth", "Kalpeni")

def run_year(ac, seed, stress, layout="barrier", gw_names=("Agatti", "Kavaratti", "Minicoy", "Androth", "Kalpeni"), radio="R2", anchors=True,
             gmax=8.0, coast_mode="pin", hours=H, dt_sub=4, dag=True, point_sigma_deg=6.0, barrier_spacing=55e3, barrier_bias=0.0,
             v2=False, eirp_cap=True, payload="eoir", dock=False, dock_sites=DOCK_DEFAULT, dock_cap=4, dock_charge_w=150.0, dock_soc=0.20, gale_frac=1.05,
             takeoff_w100=12.0, guard_m=60e3, demand=256e3, user_gain=5.0, mac_duty=0.5, mac_eff=0.7,
             era5=None, era5_year=0, ais=None, eez=None, h0=0, n_standby=0, relief=False, relief_soc=0.55, float_docks=0, inject_fail=None, series=False,
             dock_policy="soc", pnr_reserve=0.12, pnr_margin=0.06, solar_aware=False, forecast="persist"):
    """One simulated year. v2=False reproduces the original package model (Shannon rate, 66.6 km links, 0.5 half-duplex, 0.5% link failure, fixed detection
    constants). v2=True switches on: OFDM MCS rates, 8-sector antennas, SINR/channel plan/half-duplex MAC, Rician fading, EIRP cap, sensor physics.
    dock=True enables island docking; coast_mode in {pin = hold at the limit at max power; ditch = planned ditching + 72 h boat recovery; standoff = predictive docking when the swarm is pushed toward Kerala, pin as last resort}; era5/ais/eez = paths to replace the synthetic wind, ship traffic, border."""
    set_border(DIO.load_eez(eez) if eez else None)
    rng = np.random.default_rng(seed); st, gws, nb_ = make_layout(layout, gw_names, spacing=barrier_spacing); n = len(st); doy = (np.arange(H)//24) % 365 + 1; G = len(gws)
    # ---- dock sites (islands + optional floating platforms on the border line) and standby pool (make-before-break relief)
    D_xy = np.array([xy(GW_ALL[g][0], GW_ALL[g][1]) for g in dock_sites]) if dock else np.zeros((0, 2))
    if dock and float_docks: D_xy = np.vstack([D_xy, border_at(np.linspace(0, BORDER_LEN, float_docks + 2)[1:-1]) + np.array([25e3, 0.0])])
    ND = len(D_xy); slot_xy = st.copy(); n_slots = len(st); S = int(n_standby) if (dock and ND) else 0
    if S: st = np.vstack([st, D_xy[np.arange(S) % ND]])
    n = len(st)
    cfg = dict(RADIO[radio]); cfg2 = dict(RM.RADIO2[radio]); tx_dbm = RM.tx_power(cfg2, eirp_cap)
    if era5: uvX, grad, ghi, wc = DIO.era5_forcing(era5, era5_year, n, seed); stress_flag = False
    else: uvX, grad, ghi, wc = build_forcing(seed, stress, n)
    ghi = ghi[:n]; uv = np.c_[-uvX[:, 0], uvX[:, 1]]                                                                   # (east, north)
    gh = np.array([GW_ALL[g][2] for g in gw_names]); R_GW = hz(gh, 100.0)
    dg = np.linalg.norm(st[:, None, :] - gws[None, :, :], axis=2).min(1); isA = (dg < 60e3) if anchors else np.zeros(n, bool)
    isA[n_slots:] = False
    V1, P1, Vmp1, Vc1 = tables(ac, 300.0); V2, P2, Vmp2, Vc2 = tables(ac, 500.0)
    Vmp = np.where(isA, Vmp2, Vmp1); Vcap = np.where(isA, Vc2, Vc1); Pcap = np.where(isA, 500.0, 300.0); eco_th = np.where(isA, 0.15, 0.30)
    cap = ac.batt_wh; E = np.full(n, 0.9*cap); pos = st.copy(); dead = np.zeros(n, bool); ditched = np.zeros(n, bool); ditch_until = np.zeros(n)
    hotel = ac.hotel_w; p_sol = ghi*ac.solar_area*ac.solar_eff*0.90; dt = 3600.0/dt_sub
    # ---- docking state
    docked = np.zeros(n, bool); going = np.zeros(n, bool); dock_of = -np.ones(n, int); dock_n = np.zeros(max(ND, 1), int); dock_sessions = 0; dock_wh = 0.0; docked_h = 0.0
    slot = np.r_[np.arange(n_slots), -np.ones(n - n_slots, int)]; relief_of = -np.ones(n, int); handoffs = 0
    if S: docked[n_slots:] = True; dock_of[n_slots:] = np.arange(S) % ND; np.add.at(dock_n, np.arange(S) % ND, 1)
    # ---- vessels: synthetic random walk (default) or AIS replay
    vr = np.random.default_rng(seed + 5)
    if ais:
        vt, vais, TRK = DIO.load_ais(ais); NV = len(vt); T_ais = len(TRK); vp = np.where(np.isnan(TRK[0]), 1e9, TRK[0]); vh = np.zeros(NV); vs = np.zeros(NV)
        isuser = (vt == "fish") | (vt == "kochi")
    else:
        vt, vp, vais, vh, vs = vessels_init(vr); NV = len(vt); isuser = (vt == "fish") | (vt == "kochi")
    kochi = xy(9.93, 76.27)
    # ---- sensor tables (v2)
    tgt_h = np.array([SN.TARGET[t]["h"] for t in vt]); tgt_rcs = np.array([SN.TARGET[t]["rcs"] for t in vt]); R_ais = np.array([SN.ais_range(t) for t in vt])
    R_eo_c = np.array([SN.eo_range(t) for t in vt]); R_eo_m = np.array([SN.eo_range(t, True) for t in vt]); eo_p = SN.eo_search_prob()
    rvar = {"radar_lite": "lite", "radar_maritime": "maritime"}.get(payload)
    # ---- access radius from the link budget (v2)
    g_drone = cfg2["g"] - 1.5
    snr_acc = lambda d_, tx_d, tx_u, gu: np.minimum(tx_d + g_drone + gu, tx_u + gu + g_drone) - RM.fspl(d_, cfg2["access"]) - RM.NOISE(cfg2["bw"]) - 6.0
    tx_user = min(33.0, RM.EIRP_CAP_DBM - user_gain) if eirp_cap else 33.0
    if v2: dd_ = np.linspace(1e3, 80e3, 800); okr = np.where(snr_acc(dd_, tx_dbm, tx_user, user_gain) >= RM.MCS_SNR[0])[0]; R_ACC = min(float(dd_[okr[-1]]) if len(okr) else 1e3, float(hz(100.0, 5.0)))
    else: R_ACC = 30e3
    pending = [set() for _ in range(n)]; reports = []; detect = {}; crossings = []; comp_hist = {}
    acc = dict(occ=[], conn=[], conn_incl=[], area=[], al=0.0, avail=0.0, shore=0, cov_b=[], ncomp=[], single=0, lead_ch=0, users=0, tiers=np.zeros(4), served=0, hops=[], rates=[], tot_tp=[],
               clamp=0, ditch=0, Eret=0.0, Etot=0.0, gwuse=np.zeros(G), off=[], links=[], thr=[])
    prev_leader = -np.ones(n, int); t0 = time.time(); Wnorm = lambda W: np.linalg.norm(W, axis=1)
    def wind_at(p_, h_):
        rel = np.clip(p_ - np.array([530e3, 225e3]), -600e3, 600e3)
        dW = np.stack([grad[h_, 0]*rel[:, 0] + grad[h_, 1]*rel[:, 1], grad[h_, 2]*rel[:, 0] + grad[h_, 3]*rel[:, 1]], axis=1)
        return uv[h_][None, :] + np.clip(dW, -3.0, 3.0)
    drain = np.full(n, 150.0); pnr_mw = np.full(n, 1e9); lead_h = np.zeros(n); eco_dyn = eco_th.copy(); Pmin_i = np.where(isA, np.min(P2), np.min(P1))
    for h in range(h0, h0 + hours):
        Wc = uv[h]; Pacc = np.zeros(n); Pret = np.zeros(n)
        rec = ditched & (h >= ditch_until)
        if rec.any(): ditched[rec] = False; dead[rec] = False; E = np.where(rec, 0.9*cap, E)
        # ---------------- docking decisions (hourly cadence)
        if solar_aware:                                                                                       # reserve = energy to survive until the forecast solar income covers the hold power
            hz_ = np.arange(h, min(h + 30, len(uv))); fc = p_sol[:, hz_] if forecast == "perfect" else p_sol[:, np.maximum(hz_ - 24, 0)]; chg = fc > (Pmin_i[:, None] + hotel)
            first = np.where(chg.any(1), chg.argmax(1), 30); eco_dyn = np.clip((Pmin_i + hotel)*first/cap + 0.08, 0.10, 0.55); eco_dyn = np.where(isA, np.minimum(eco_dyn, 0.35), eco_dyn)
        if inject_fail:
            for (hf, idx_f, dur_f) in inject_fail:
                if h == hf: ditched[idx_f] = True; ditch_until[idx_f] = h + dur_f; going[idx_f] = False
        force = np.zeros(n, bool)
        if dock and ND:
            if dock_policy == "pnr":                                                                             # point-of-no-return: energy margin to reach the nearest feasible dock
                W0p = wind_at(pos, h); dvp = D_xy[None] - pos[:, None, :]; dlp = np.linalg.norm(dvp, axis=2) + 1e-9; gsp = Vcap[:, None] + np.einsum("ijk,ik->ij", dvp, W0p)/dlp
                ttp = dlp/np.maximum(gsp, 0.1); Ptp = np.where(isA, np.interp(Vcap, V2, P2), np.interp(Vcap, V1, P1))[:, None]; needp = np.where(gsp > 2.5, (Ptp + hotel)*ttp/3600.0, np.inf)
                pnr_mw = E - needp.min(1) - pnr_reserve*cap; lead_h = dlp.min(1)/(0.8*Vcap)/3600.0 + 1.0                  # margin (Wh) and the time a relief drone needs to arrive (+1 h buffer)
            to = docked & (E > 0.85*cap) & (np.linalg.norm(Wc) < takeoff_w100) & (slot >= 0)
            if to.any(): np.subtract.at(dock_n, dock_of[to], 1); dock_of[to] = -1; docked[to] = False
            if relief:                                                                                           # make-before-break relief with contract-net bids
                W0r = wind_at(pos, h); flyr = ~(dead | ditched | docked)
                for i in np.where(relief_of >= 0)[0]:
                    j = relief_of[i]
                    if dead[j] or ditched[j]: relief_of[i] = -1; slot[j] = -1; continue
                    if flyr[j] and np.linalg.norm(pos[j] - slot_xy[slot[i]]) < 5e3: handoffs += 1; relief_of[i] = -1; slot[i] = -1; force[i] = bool(flyr[i] and not going[i])
                busy = np.zeros(n, bool); busy[relief_of[relief_of >= 0]] = True
                needy = np.where(flyr & (slot >= 0) & ~busy & (relief_of < 0) & ~going & ((((pnr_mw - pnr_margin*cap)/np.maximum(drain, 30.0)) < lead_h) if dock_policy == "pnr" else (E/cap < relief_soc)))[0]; needy = needy[np.argsort(E[needy])]
                avail = docked & (slot < 0) & (E > 0.85*cap) & (np.linalg.norm(Wc) < takeoff_w100)
                for i in needy:
                    cand = np.where(avail)[0]
                    if len(cand) == 0: break
                    dv_ = slot_xy[slot[i]] - pos[cand]; dl_ = np.linalg.norm(dv_, axis=1) + 1e-9; gs_ = Vcap[cand] + np.einsum("ij,ij->i", dv_, W0r[cand])/dl_
                    bid = E[cand]/cap - 0.02*dl_/np.maximum(gs_, 1.0)/3600.0                                     # bid = charge - travel-time penalty (contract net)
                    j = cand[int(np.argmax(bid))]; avail[j] = False; np.subtract.at(dock_n, dock_of[j:j + 1], 1); dock_of[j] = -1; docked[j] = False
                    relief_of[i] = j; slot[j] = slot[i]; st[j] = slot_xy[slot[i]]
            fl = ~(dead | ditched | docked | going); W0 = wind_at(pos, h); soc0 = E/cap
            dv = D_xy[None, :, :] - pos[:, None, :]; dl = np.linalg.norm(dv, axis=2) + 1e-9
            gs = Vcap[:, None] + np.einsum("ijk,ik->ij", dv, W0)/dl                                                   # ground speed toward each dock at max airspeed
            tt = dl/np.maximum(gs, 0.1); ok = gs > 2.5
            Pt = np.where(isA, np.interp(Vcap, V2, P2), np.interp(Vcap, V1, P1))[:, None]; need = (Pt + hotel)*tt/3600.0; ok &= need < (E[:, None] - 0.12*cap)
            used = dock_n + np.bincount(dock_of[going], minlength=ND)[:ND]; ok &= (used < dock_cap)[None, :]
            nrm = coast_normal(pos[:, 1]); threat = (coast_mode == "standoff") & ((coast_x(pos[:, 1]) - 20e3 - pos[:, 0]) < guard_m) & (np.einsum("ij,ij->i", W0, nrm) > 2.0)
            trig = fl & ((((pnr_mw < pnr_margin*cap)) if dock_policy == "pnr" else (soc0 < dock_soc)) | (Wnorm(W0) > gale_frac*Vcap) | threat | force)
            cand = np.where(ok, tt, np.inf); best = cand.argmin(1); sel = trig & np.isfinite(cand[np.arange(n), best])
            if sel.any(): going[sel] = True; dock_of[sel] = best[sel]
        for s in range(dt_sub):
            W = wind_at(pos, h)
            tgt = st.copy()
            if barrier_bias and layout == "barrier" and 152 <= doy[h] <= 273: tgt[:nb_, 0] -= barrier_bias
            if going.any(): tgt[going] = D_xy[dock_of[going]]
            d = tgt - pos; dist = np.linalg.norm(d, axis=1) + 1e-9; soc = E/cap; eco = (soc < (eco_dyn if solar_aware else eco_th)) & ~going
            gm = np.where(isA, 2*gmax, gmax); gdes = d/dist[:, None]*np.minimum(dist/1800.0, gm)[:, None]
            areq = gdes - W; Vreq = np.linalg.norm(areq, axis=1) + 1e-9
            Vuse = np.clip(np.where(dist < 3e3, Vreq + 1.5, Vreq), Vmp, Vcap); areq = np.where(eco[:, None], -W, areq); Vuse = np.where(eco, Vmp, Vuse)
            dirv = areq/(np.linalg.norm(areq, axis=1)[:, None] + 1e-9); off = dead | ditched | docked
            ground = np.where(off[:, None], 0.03*W, Vuse[:, None]*dirv + W); ground[docked] = 0.0; pos = pos + ground*dt
            if going.any():                                                                                          # landing
                arr = going & (np.linalg.norm(D_xy[np.maximum(dock_of, 0)] - pos, axis=1) < 3e3) & ~dead & ~ditched
                if arr.any(): docked[arr] = True; going[arr] = False; pos[arr] = D_xy[dock_of[arr]]; np.add.at(dock_n, dock_of[arr], 1); dock_sessions += int(arr.sum())
            cl = (pos[:, 0] > coast_x(pos[:, 1]) - 20e3) & ~docked
            if cl.any():
                pos[cl, 0] = (coast_x(pos[:, 1]) - 20e3)[cl]
                if coast_mode in ("pin", "standoff"): acc["clamp"] += int(cl.sum())
                else:
                    nd_ = cl & ~ditched
                    if nd_.any(): ditched[nd_] = True; ditch_until[nd_] = h + 72; acc["ditch"] += int(nd_.sum()); going[nd_] = False; dock_of[nd_ & ~docked] = -1
            Pp = np.where(isA, np.interp(Vuse, V2, P2), np.interp(Vuse, V1, P1))
            if coast_mode in ("pin", "standoff"): Pp = np.where(cl, Pcap, Pp)
            Pp = np.where(off | ditched, 0.0, Pp); Pacc += Pp/dt_sub; Pret += np.where(dist > 5e3, Pp, 0.0)/dt_sub
        off = dead | ditched; load = Pacc + np.where(off, 0.3*hotel, np.where(docked, 0.6*hotel, hotel)); chg = np.where(docked, dock_charge_w, 0.0); net = p_sol[:, h] + chg - load
        E_old = E.copy(); drain = np.where(docked, drain, 0.7*drain + 0.3*np.maximum(load - p_sol[:, h]*0.95, 30.0)); E = np.minimum(E + np.where(net > 0, 0.95*net, net), cap); dock_wh += float(((E - E_old)*docked).clip(0).sum())
        nd = (E < 0.10*cap) & ~docked; E = np.where(nd, 0.10*cap, E)
        dead = np.where(nd, True, np.where(E > 0.25*cap, False, dead)); going &= ~dead; fly = ~(dead | ditched | docked); comm = ~(dead | ditched)
        occ_ = np.zeros(n_slots, bool); idx_ = np.where(fly & (slot >= 0))[0]
        if len(idx_): on_ = np.linalg.norm(pos[idx_] - slot_xy[slot[idx_]], axis=1) < 25e3; occ_[slot[idx_][on_]] = True
        acc["occ"].append(float(occ_.mean()))
        acc["Eret"] += Pret.sum(); acc["Etot"] += Pacc.sum(); acc["al"] += fly.mean(); acc["avail"] += comm.mean(); docked_h += docked.mean(); acc["off"].append(np.linalg.norm(st - pos, axis=1)[fly].mean()/1e3 if fly.any() else 0.0)
        # ---- graph: nodes 0..G-1 gateways, G..G+n-1 drones
        P_all = np.vstack([gws, pos]); m = G + n; al = np.concatenate([np.ones(G, bool), comm]); hts = np.r_[gh, np.where(docked, 10.0, 100.0)]
        if v2:
            heading = rng.uniform(0, 2*np.pi, m)
            snr_m, dd, phi = RM.link_matrix(P_all, heading, cfg2, rng, sigma_deg=point_sigma_deg, tx=tx_dbm, fading=True)
            A = (snr_m >= RM.MCS_SNR[0]) & (dd <= hz(hts[:, None], hts[None, :])) & al[:, None] & al[None, :]; A[:G, :G] = False; np.fill_diagonal(A, False); RT = None
        else:
            dd = np.linalg.norm(P_all[:, None, :] - P_all[None, :, :], axis=2)
            if cfg["point"]: th = np.abs(rng.normal(0, point_sigma_deg, (m, m))); loss = rng.uniform(0, 3.0, (m, m)) + 12.0*(th/35.0)**2; loss = np.triu(loss, 1); loss = loss + loss.T
            else: loss = np.zeros((m, m))
            RT = rate(dd, cfg["f"], cfg["bw"], cfg["g"], extra=loss)
            A = np.zeros((m, m), bool); dr = slice(G, m)
            A[dr, dr] = (dd[dr, dr] <= 66.6e3); A[:G, dr] = dd[:G, dr] <= R_GW[:, None]; A[dr, :G] = A[:G, dr].T
            A &= (RT > 0) & al[:, None] & al[None, :]; fail = np.triu(rng.random((m, m)) < 0.005, 1); A &= ~(fail | fail.T); np.fill_diagonal(A, False)
        Af = A.copy(); Af[:G, :G] = True; np.fill_diagonal(Af, False)
        _, lab = connected_components(csr_matrix(Af), directed=False); gl = lab[0]; dlab = lab[G:]
        comp_hist[h] = (dlab.copy(), gl, comm.copy())
        comps = {}
        for i in np.where(comm)[0]: comps.setdefault(dlab[i], []).append(i)
        acc["ncomp"].append(len(comps)); acc["single"] += (len(comps) == 1)
        for c, M in comps.items():
            cand_ = [prev_leader[i] for i in M if prev_leader[i] in M]; ldr = max(set(cand_), key=cand_.count) if cand_ else min(M)
            for i in M:
                if prev_leader[i] != ldr and h > 0: acc["lead_ch"] += 1
                prev_leader[i] = ldr
        prev_leader[~comm] = -1
        # ---- routing + per-flow bandwidth sharing
        for _it in range(3 if v2 else 1):
            dist_, pred = shortest_path(csr_matrix(A), method="D", unweighted=True, directed=False, indices=np.arange(G), return_predecessors=True)
            bestg = np.argmin(dist_, axis=0); dmin = dist_[bestg, np.arange(m)]; reach = np.isfinite(dmin) & al; reach[:G] = True
            par = np.array([pred[bestg[v], v] if reach[v] and v >= G else -1 for v in range(m)])
            if not v2: break
            depth = np.where(np.isfinite(dmin), dmin, 0).astype(int); capv = RM.edge_capacity(P_all, heading, par, depth, G, cfg2, snr_m, phi, dd, duty=mac_duty, mac_eff=mac_eff, tx=tx_dbm)
            bad = np.where((par >= 0) & (capv <= 0) & (np.arange(m) >= G))[0]
            if len(bad) == 0: break
            A[par[bad], bad] = False; A[bad, par[bad]] = False                                                       # a link whose SINR is below MCS0 is not a usable route
        acc["shore"] += (reach[G:] & fly).any(); acc["conn"].append(float((reach[G:] & fly).sum()/max(fly.sum(), 1))); acc["conn_incl"].append(float((reach[G:] & comm).sum()/max(comm.sum(), 1)))
        if v2: acc["links"].append(float((capv[G:][par[G:] >= 0]).mean()) if (par[G:] >= 0).any() else 0.0)
        isl_xy = np.array([xy(*v) for v in ISL.values()]); t_cov = (np.linalg.norm(vp[:, None, :] - isl_xy[None, :, :], axis=2).min(1) < 30e3) | (vp[:, 0] > coast_x(vp[:, 1]) - 40e3)
        user_idx = np.where(isuser & ~t_cov & (vp[:, 0] < 5e8))[0]
        serve = reach[G:] & fly
        up = vp[user_idx]; du = np.linalg.norm(up[:, None, :] - pos[None, :, :], axis=2); du[:, ~serve] = 1e12; jn = du.argmin(1) if len(user_idx) else np.zeros(0, int)
        dn = du[np.arange(len(user_idx)), jn] if len(user_idx) else np.zeros(0); ok = dn <= R_ACC; nu = len(user_idx)
        cnt = np.bincount(jn[ok], minlength=n).astype(float); sub = cnt.copy(); order = np.argsort(-np.where(reach[G:], dmin[G:], -1))
        for v in order:
            p = par[G + v]
            if reach[G + v] and p >= G: sub[p - G] += sub[v]
        sh = np.full(n, np.inf)
        for v in np.argsort(np.where(reach[G:], dmin[G:], 1e9)):
            if not reach[G + v]: continue
            p = par[G + v]; cap_e = capv[G + v] if v2 else 0.5*RT[p, G + v]; f_ = max(sub[v], 1.0); s_ = cap_e/f_ if p < G else min(sh[p - G], cap_e/f_); sh[v] = s_
        if v2:
            snr_u = snr_acc(np.where(ok, dn, 1e5), tx_dbm, tx_user, user_gain) - rng.uniform(0, 3.0, len(dn)); acc_rate = RM.mcs_rate(snr_u, cfg2["bw"])*mac_eff
        else: acc_rate = rate(np.where(ok, dn, 1e5), cfg["access"], cfg["bw"], 8.0, g2=5.0, tx=33.0)
        r_u = np.where(ok, np.minimum(np.minimum(demand, sh[jn] if nu else 0), acc_rate/np.maximum(cnt[jn], 1)), 0.0)
        acc["users"] += nu; acc["served"] += ok.sum()
        for k, th_ in enumerate((9.6e3, 64e3, 256e3, 1e6)): acc["tiers"][k] += (r_u >= th_).sum()
        if ok.any(): acc["hops"].extend(dmin[G + jn][ok].tolist()); acc["rates"].extend(r_u[ok].tolist())
        for v in np.where(serve)[0]: acc["gwuse"][bestg[G + v]] += 1
        acc["tot_tp"].append(float(r_u.sum())); cp = pos[serve]
        acc["area"].append(float((np.linalg.norm(AREA_PTS[:, None, :] - cp[None, :, :], axis=2).min(1) <= R_ACC).mean()) if len(cp) else 0.0)
        # ---- vessels (15 min steps) and detections
        monsoon = 152 <= doy[h] <= 273; w10 = float(w10_from_w100(np.linalg.norm(Wc)))
        for q in range(4):
            old = vp.copy()
            if ais:
                ti = (h*4 + q) % T_ais; vp = np.where(np.isnan(TRK[ti]), 1e9, TRK[ti]); valid = (old[:, 0] < 5e8) & (vp[:, 0] < 5e8) & (ti > 0)
            else:
                vh = vh + vr.normal(0, 0.15, NV)*(vt == "fish") + vr.normal(0, 0.15, NV)*(vt == "intruder")
                kb = np.where(vt == "kochi")[0]
                if len(kb): hk = np.arctan2(kochi[1] - vp[kb, 1], kochi[0] - vp[kb, 0]); outbound = vp[kb, 0] > 780e3; vh[kb] = np.where(outbound, np.pi, hk*0.1)
                vp = vp + np.c_[np.cos(vh), np.sin(vh)]*vs[:, None]*900.0
                ca = vt == "cargo"; vp[ca, 0] = np.where(vp[ca, 0] > 1060e3, 0.0, np.where(vp[ca, 0] < 0, 1060e3, vp[ca, 0]))
                ko = vt == "kochi"; vp[ko, 0] = np.where(vp[ko, 0] < 0, 0.0, vp[ko, 0])
                fi = (vt == "fish") | (vt == "intruder"); lim = np.where(vt == "intruder", 260e3, 1000e3); lo = np.where(vt == "intruder", 20e3, 150e3)
                refl = fi & ((vp[:, 0] < lo) | (vp[:, 0] > np.minimum(lim, coast_x(vp[:, 1]) - 10e3))); vh = np.where(refl, np.pi - vh, vh); vp[:, 0] = np.where(fi, np.clip(vp[:, 0], lo, np.minimum(lim, coast_x(vp[:, 1]) - 10e3)), vp[:, 0])
                vp[:, 1] = np.clip(vp[:, 1], 5e3, 450e3); valid = np.ones(NV, bool)
            inb = (vp[:, 1] > BORDER[0, 1]) & (vp[:, 1] < BORDER[-1, 1]) & valid; cr = inb & ((old[:, 0] - border_x(old[:, 1]))*(vp[:, 0] - border_x(vp[:, 1])) < 0)
            for v in np.where(cr)[0]: crossings.append((h*4 + q, int(v), bool(~vais[v])))
            if fly.any():
                D = np.linalg.norm(vp[:, None, :] - pos[None, :, :], axis=2); D[:, ~fly] = 1e12; k = D.argmin(1); dm = D[np.arange(NV), k]
                if v2:
                    p_ais = np.where(vais & (dm <= R_ais), SN.SENSOR["ais_pd"], 0.0)
                    R_eo = R_eo_m if monsoon else R_eo_c; p_eo = eo_p*np.clip((R_eo - dm)/(0.3*R_eo), 0, 1)*(~vais)
                    p_rad = SN.radar_pd(dm, tgt_rcs, rvar, w10, h_target=tgt_h)*(~vais) if rvar else 0.0
                    pdet = np.maximum(np.maximum(p_ais, p_eo), p_rad)
                else: pdet = np.where(vais, np.where(dm <= 50e3, 0.95, 0.0), np.where(dm <= 15e3, 0.8, np.clip(0.8*(25e3 - dm)/10e3, 0, 0.8)))
                for v in np.where(vr.random(NV) < pdet)[0]:
                    rid = len(reports); reports.append(dict(gen=h + q/4.0, delivered=None)); pending[k[v]].add(rid); detect.setdefault(int(v), []).append((h*4 + q, rid))
        for i in np.where(~comm)[0]: pending[i] = set()
        for c, M in comps.items():
            Us = set().union(*[pending[i] for i in M])
            if c == gl:
                for rid in Us:
                    r = reports[rid]
                    if r["delivered"] is None: r["delivered"] = max(float(h), r["gen"]) if r["gen"] < h else r["gen"] + 0.01
                Us = set()
            for i in M: pending[i] = set(Us)
        acc["cov_b"].append(float((np.linalg.norm(BORDER_PTS[:, None, :] - pos[None, fly, :], axis=2).min(1) <= 25e3).mean()) if fly.any() else 0.0)
        if h % 2000 == 0: print("hour", h, round(time.time() - t0), "s", flush=True)
    # ---------------- summary
    hh = max(hours, 1); out = dict(n_drones=n, n_slots=n_slots, n_standby=n - n_slots, slot_occupancy=float(np.mean(acc["occ"])), relief_handoffs=handoffs, n_gateways=G, mass=float(ac.mass), hotel_w=float(ac.hotel_w), payload=payload, v2=v2, aloft=acc["al"]/hh, docked_share=docked_h/hh, available=acc["avail"]/hh,
        shore_link=acc["shore"]/hh, fleet_connected=float(np.mean(acc["conn"])), fleet_connected_p10=float(np.percentile(acc["conn"], 10)), fleet_connected_incl_docked=float(np.mean(acc["conn_incl"])),
        single_piece=acc["single"]/hh, mean_pieces=float(np.mean(acc["ncomp"])), max_pieces=int(max(acc["ncomp"])), leader_changes_per_drone_day=acc["lead_ch"]/n/(hh/24.0),
        off_station_mean_km=float(np.mean(acc["off"])), return_energy_share=acc["Eret"]/max(acc["Etot"], 1), coast_clamp_dh=acc["clamp"]/dt_sub, ditch_events=acc["ditch"],
        dock_sessions=dock_sessions, dock_sessions_per_drone_year=dock_sessions/n*(8760.0/hh), dock_energy_kwh=dock_wh/1e3, access_radius_km=R_ACC/1e3,
        open_sea_area_service=float(np.mean(acc["area"])), mean_users_out_of_terrestrial=acc["users"]/hh, users_in_access=acc["served"]/max(acc["users"], 1),
        ge_9k6=acc["tiers"][0]/max(acc["users"], 1), ge_64k=acc["tiers"][1]/max(acc["users"], 1), ge_256k=acc["tiers"][2]/max(acc["users"], 1), ge_1M=acc["tiers"][3]/max(acc["users"], 1),
        mean_hops=float(np.mean(acc["hops"])) if acc["hops"] else None, median_user_kbps=float(np.median(acc["rates"])/1e3) if acc["rates"] else None,
        mean_link_kbps=float(np.mean(acc["links"])/1e3) if acc["links"] else None, mean_network_Mbps=float(np.mean(acc["tot_tp"])/1e6),
        gateway_share={g: float(acc["gwuse"][i]/max(acc["gwuse"].sum(), 1)) for i, g in enumerate(gw_names)})
    if series: out["conn_series"] = [float(x) for x in acc["conn"]]
    dl = [r for r in reports if r["delivered"] is not None]; lat = np.array([r["delivered"] - r["gen"] for r in dl])
    out["relay"] = dict(reports=len(reports), delivered=len(dl)/max(len(reports), 1), within_5min=float((lat <= 5/60).mean()) if len(lat) else None, within_1h=float((lat <= 1).mean()) if len(lat) else None,
                        p99_h=float(np.percentile(lat, 99)) if len(lat) else None)
    cr = {True: [0, 0, []], False: [0, 0, []]}
    for (stp, v, dk) in crossings:
        cr[dk][0] += 1; ds = [(s_, rid) for s_, rid in detect.get(v, []) if abs(s_ - stp) <= 4]
        if ds:
            cr[dk][1] += 1; r = reports[min(ds)[1]]
            if r["delivered"] is not None: cr[dk][2].append(r["delivered"] - r["gen"])
    def cs(k): e, o, L = cr[k]; return dict(crossings=e, observed=o/max(e, 1), alert_delivered=len(L)/max(e, 1), alert_within_1h=float(np.mean(np.array(L) <= 1)*len(L)/max(e, 1)) if L else 0.0)
    cb = np.array(acc["cov_b"]); out["border"] = dict(AIS=cs(False), dark=cs(True), line_cov_mean=float(cb.mean()), line_cov_p10=float(np.percentile(cb, 10)), line_ge90_hours=float((cb >= 0.9).mean()))
    if dag and hours >= 5000 and h0 == 0:
        out["dag"] = []
        for w0 in (500, 4000):
            w1 = w0 + 336; led = [DAGLedger(f"D{i}") for i in range(n)]; gwl = DAGLedger("GW"); drng = np.random.default_rng(9); born = {}; forged = 0; rej = 0
            for h in range(w0, w1):
                dlab, gl, alive_ = comp_hist[h]
                for i in np.where(alive_)[0]:
                    for _ in range(drng.poisson(0.5)): born[led[i].add(h, f"d{h}_{i}")] = h
                cm = {}
                for i in np.where(alive_)[0]: cm.setdefault(dlab[i], []).append(i)
                for c, M in cm.items():
                    allr = {}
                    for i in M: allr.update(led[i].recs)
                    if c == gl: allr.update(gwl.recs)
                    if h % 40 == 0 and allr:
                        f0 = next(iter(allr.values())); allr["FORGED%d" % h] = ("FORGED%d" % h, f0[1], "TAMPERED", f0[3], f0[4]); forged += 1
                    recs = list(allr.values())
                    for i in M: rej += led[i].merge(recs, now=h)[1]
                    if c == gl: gwl.merge(recs, now=h)
            arr = [gwl.arrival[r] - born[r] for r in born if r in gwl.arrival]
            out["dag"].append(dict(window_start_h=w0, records=len(born), at_shore_after_14d=len([r for r in born if r in gwl.recs])/max(len(born), 1), median_delay_h=float(np.median(arr)) if arr else None,
                                   p90_delay_h=float(np.percentile(arr, 90)) if arr else None, forged_injected=forged, forged_accepted=len([r for r in gwl.recs if str(r).startswith("FORGED")]), rejections=rej))
    return out
if __name__ == "__main__":
    print("EEZ arc length %.0f km; border x range %.0f-%.0f km" % (BORDER_LEN/1e3, BORDER[:, 0].min()/1e3, BORDER[:, 0].max()/1e3))
    ac = make_ac(12, 18, 14, "eoir", sector_antenna=False); t = time.time(); r = run_year(ac, 600, True, hours=450, dag=False); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, (dict, list))}); print(round(time.time()-t), "s for 450 h")
