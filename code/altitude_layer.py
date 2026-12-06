"""3D high-altitude relay layer (1000-3000 m) for the hourly maritime fleet simulation.
Relay-chain drones (everything beyond the 8 border-line drones of the barrier layout) may climb to 100-3000 m; line drones stay low for sensing. Models:
 (1) radio horizon + link budget -> relay spacing (spacing_table); (2) climb energy, density-scaled power/speed, solar above the cloud deck;
 (3) wind-shear profile with 900/850/700 hPa levels (ERA5 pressure-level CSV or synthetic monsoon-jet profile) and an automatic altitude drop rule;
 (4) layout toggle A = barrier line + relay chain + standby at island docks, B = localised clusters around floating platforms with local docks.
Python only, ~15 s per 1500 simulated hours on one core."""
import csv, json, sys, time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
import theater as T, radio_mac as RM, data_io as DIO
from aircraft import solar_clear_w_m2
LEVELS = np.array([100.0, 500.0, 1000.0, 1500.0, 2000.0, 3000.0]); PL_HPA = (900, 850, 700); PL_Z = np.array([989.0, 1457.0, 3012.0])      # ISA heights of the pressure levels
RHO0 = 1.225; ETA_CLIMB = 0.55; Z_CLOUD_TOP = 3500.0; Z_CLOUD_BASE = 1500.0                                                                   # ASSUMED climb efficiency and monsoon cloud deck
def isa_rho(z): return RHO0*(1 - 2.25577e-5*np.asarray(z, float))**4.2559
def level_tables(ac, Pcap=300.0):
    out = []
    for z in LEVELS:
        s = float(np.sqrt(RHO0/isa_rho(z))); V, P, Vmp, Vc = T.tables(ac, Pcap/s); out.append((V*s, P*s, Vmp*s, Vc*s))       # same CL: TAS x s, power x s, density lowers drag so the power cap buys speed
    return out
def climb_energy_wh(mass, dz, eta=ETA_CLIMB): return mass*9.81*dz/3600.0/eta
# ------------------------------------------------------------------ wind profile
class WindProfile:
    """Wind vector (east, north) at altitude z for hour h. Modes: 'powerlaw' (alpha), 'jet' (synthetic Findlater-type factors on 900/850/700 hPa, stronger in Jun-Sep), 'file' (ERA5 pressure-level CSV)."""
    JET = {"monsoon": (1.15, 1.30, 1.05), "winter": (1.05, 1.00, 0.75)}
    def __init__(self, uv100, mode="jet", alpha=0.14, pl=None, jet_scale=1.0):
        self.uv, self.mode, self.alpha, self.pl, self.js = uv100, mode, alpha, pl, jet_scale; self.doy = (np.arange(len(uv100))//24) % 365 + 1
    def at(self, h, z):
        z = np.atleast_1d(np.asarray(z, float)); u0 = self.uv[h]; c0 = u0[0] + 1j*u0[1]
        if self.mode == "powerlaw": r = (z/100.0)**self.alpha; return np.stack([c0.real*r, c0.imag*r], axis=-1)
        if self.mode == "jet":
            f = np.array(self.JET["monsoon" if 152 <= self.doy[h] <= 273 else "winter"]); f = 1 + (f - 1)*self.js; zs = np.r_[100.0, PL_Z]; r = np.interp(np.log(np.maximum(z, 100.0)), np.log(zs), np.r_[1.0, f]); return np.stack([c0.real*r, c0.imag*r], axis=-1)
        zs = np.r_[100.0, self.pl["z"][h]]; vals = np.r_[c0, self.pl["uv"][h]]; x = np.log(np.maximum(z, 100.0)); c = np.interp(x, np.log(zs), vals.real) + 1j*np.interp(x, np.log(zs), vals.imag); return np.stack([c.real, c.imag], axis=-1)
def load_pressure_levels(path):
    """CSV columns: time,u_900,v_900,u_850,v_850,u_700,v_700 [,z_900,z_850,z_700 (m)] - east/north wind in m/s, hourly, 8760 h per year (Feb 29 dropped). Heights default to ISA."""
    rows = [r for r in csv.DictReader(open(path)) if str(r.get("time", ""))[5:10] != "02-29"]; uv = np.array([[complex(float(r["u_%d" % p]), float(r["v_%d" % p])) for p in PL_HPA] for r in rows])
    z = np.array([[float(r.get("z_%d" % p) or PL_Z[i]) for i, p in enumerate(PL_HPA)] for r in rows]); return dict(uv=uv, z=z)
def make_synthetic_pl(path, surface_csv="../data/generated/era5_like_9.5N_72E.csv", seed=11):
    """Stand-in pressure-level file built from the surface file and the jet factors above (NOT reanalysis). Direction veers 8 deg per level in the monsoon."""
    sp, dr, sw, cc = DIO.load_era5(surface_csv); rng = np.random.default_rng(seed); H = len(sp); doy = (np.arange(H) % 8760)//24 + 1; mon = (doy >= 152) & (doy <= 273); out = []
    for i in range(H):
        f = WindProfile.JET["monsoon" if mon[i] else "winter"]; th = np.radians(dr[i]); base = -sp[i]*np.exp(1j*0)*complex(np.sin(th), np.cos(th)); row = []
        for k in range(3): g = f[k]*(1 + 0.08*rng.normal()); rot = np.exp(1j*np.radians(8*k if mon[i] else -5*k)); row += [(base*g*rot).real, (base*g*rot).imag]
        out.append(row)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["time", "u_900", "v_900", "u_850", "v_850", "u_700", "v_700"])
        t = np.arange(H); 
        for i in range(H): w.writerow(["%d-%02d-%02dT%02d:00" % (2015 + i//8760, 1 + ((i % 8760)//24)//31 % 12 if False else 1, 1, i % 24)] + [round(x, 2) for x in out[i]])
    print("wrote", path, H, "hours")
# ------------------------------------------------------------------ radio horizon, link budget, spacing
def link_range_km(h1, h2, rate_kbps, tx=30.0, margin=6.0, mac_eff=0.7, half_duplex=0.5, cfg=RM.RADIO2["R2"]):
    """Largest distance at which (a) the radio horizon allows the link and (b) the MCS that carries rate_kbps per hop (after MAC and half-duplex relaying) closes with margin."""
    need = rate_kbps*1e3/(mac_eff*half_duplex); i = np.where(cfg["bw"]*RM.MCS_EFF >= need)[0]
    if len(i) == 0: return 0.0, 0.0, 0.0
    snr_req = RM.MCS_SNR[i[0]]; fs = tx + 2*cfg["g"] - snr_req - margin - RM.NOISE(cfg["bw"]); d = 10**((fs - 32.44 - 20*np.log10(cfg["f"]))/20.0); los = T.hz(h1, h2)/1e3
    return min(d, los), los, d
def spacing_table(rates=(256, 1000, 2000)):
    rows = []
    for z in (100, 500, 1000, 2000, 3000):
        r = dict(alt_m=z, horizon_air_air_km=round(T.hz(z, z)/1e3, 1), horizon_tower40_km=round(T.hz(40, z)/1e3, 1))
        for q in rates: d, los, bud = link_range_km(z, z, q); r["spacing_km_%dkbps" % q] = round(d, 1); r["budget_km_%dkbps" % q] = round(bud, 1)
        rows.append(r)
    return rows
# ------------------------------------------------------------------ layouts
def build_layout(kind, relay_km, gw_names=("Agatti", "Kavaratti", "Minicoy", "Androth", "Kalpeni")):
    if kind == "A":
        st, gws, nb = T.make_layout("barrier", gw_names, spacing=55e3, relay=relay_km*1e3); cls = np.r_[np.zeros(nb, int), np.ones(len(st) - nb, int)]; return np.array(st), gws, cls, np.zeros((0, 2))
    gws = np.array([T.xy(*T.GW_ALL[g][:2]) for g in gw_names]); L = T.BORDER_LEN; arcl = L*(np.arange(4) + 0.5)/4; plat = T.border_at(arcl) + np.array([25e3, 0.0]); st = []; cls = []
    for a in arcl:
        for k in (-1, 0, 1): st.append(T.border_at(np.array([min(max(a + k*L/12, 0), L)]))[0]); cls.append(0)
    for p in plat:
        g = gws[np.argmin(np.linalg.norm(gws - p, axis=1))]; m = max(int(np.ceil(np.linalg.norm(p - g)/(relay_km*1e3))), 1)
        for k in range(1, m + 1): st.append(g + (p - g)*k/m); cls.append(1)
    return np.array(st), gws, np.array(cls), plat
# ------------------------------------------------------------------ simulation
def run_layer(ac, seed=600, stress=True, h0=3700, hours=1500, layout="A", policy="auto", z_fixed=100.0, relay_km=60.0, n_standby=6, profile="jet", jet_scale=1.0, pl_file=None, era5=None, era5_year=0,
              dock_cap=4, dock_charge_w=150.0, dock_soc=0.20, relief_soc=0.55, drain_w=240.0, gmax=8.0, v2_tx=30.0):
    rng = np.random.default_rng(seed); st, gws, cls_slot, plat = build_layout(layout, relay_km); n_slots = len(st); G = len(gws)
    S = int(n_standby); D_isl = np.array([T.xy(*T.GW_ALL[g][:2]) for g in T.DOCK_DEFAULT]); D_xy = np.vstack([D_isl, plat]) if len(plat) else D_isl; dcap = np.r_[np.full(len(D_isl), dock_cap), np.full(len(plat), 10)]; ND = len(D_xy)
    home = D_xy[(np.arange(S) % len(D_isl))] if layout == "A" else (plat[np.arange(S) % len(plat)] if len(plat) else D_isl[np.arange(S) % len(D_isl)]); slot_xy = st.copy(); st = np.vstack([st, home]) if S else st; n = len(st)
    if era5: uvX, grad, ghi, wc = DIO.era5_forcing(era5, era5_year, n, seed)
    else: uvX, grad, ghi, wc = T.build_forcing(seed, stress, n)
    uv = np.c_[-uvX[:, 0], uvX[:, 1]]; ghi = ghi[:n]; pl = load_pressure_levels(pl_file) if pl_file else None; prof = WindProfile(uv, "file" if pl_file else profile, pl=pl, jet_scale=jet_scale)
    tabs = level_tables(ac); Vmp_l = np.array([t[2] for t in tabs]); Vc_l = np.array([t[3] for t in tabs]); cap = ac.batt_wh; hotel = ac.hotel_w; p_area = ac.solar_area*ac.solar_eff*0.90
    E = np.full(n, 0.9*cap); pos = st.copy(); lev = np.zeros(n, int); dead = np.zeros(n, bool); docked = np.zeros(n, bool); going = np.zeros(n, bool); dock_of = -np.ones(n, int); dock_n = np.zeros(ND, int)
    slot = np.r_[np.arange(n_slots), -np.ones(n - n_slots, int)]; cls = np.r_[cls_slot, -np.ones(n - n_slots, int)]; relief_of = -np.ones(n, int); up_ok = np.zeros(n, int)
    if S: docked[n_slots:] = True; dock_of[n_slots:] = np.argmin(np.linalg.norm(home[:, None, :] - D_xy[None], axis=2), axis=1); np.add.at(dock_n, dock_of[n_slots:], 1)
    fixed_lev = int(np.argmin(np.abs(LEVELS - z_fixed))); doy = (np.arange(len(uv))//24) % 365 + 1; ps = np.where(cls_slot == 1, 1, 0)
    cfg2 = RM.RADIO2["R2"]; acc = dict(fly=0.0, avail=0.0, dock=0.0, occ=[], route=[], line=[], hops=[], alt=[], hold=[], lvl=np.zeros(len(LEVELS)), climbs=0, climb_wh=0.0, sess=0, hand=0, lowered=0)
    coast_x = T.coast_x; t0 = time.time(); dt = 900.0; Wm = lambda p_, h_: uv[h_][None, :] + np.clip(np.stack([grad[h_, 0]*np.clip(p_[:, 0] - 530e3, -6e5, 6e5) + grad[h_, 1]*np.clip(p_[:, 1] - 225e3, -6e5, 6e5), grad[h_, 2]*np.clip(p_[:, 0] - 530e3, -6e5, 6e5) + grad[h_, 3]*np.clip(p_[:, 1] - 225e3, -6e5, 6e5)], axis=1), -3.0, 3.0)
    for h in range(h0, h0 + hours):
        fly = ~(dead | docked); hr = h % 24; cs = float(solar_clear_w_m2(9.5, doy[h], hr))
        # ---- altitude decision (relay class only): highest level where the wind and the hold power stay inside the drain limit
        W_s = Wm(pos, h); relay = fly & (cls == 1)
        if policy == "auto" and relay.any():
            feas = np.zeros((n, len(LEVELS)), bool)
            for k, z in enumerate(LEVELS):
                Wk = W_s + (prof.at(h, z)[0] - uv[h])[None, :]; wn = np.linalg.norm(Wk, axis=1); Vk, Pk, Vmpk, Vck = tabs[k]; Ph = np.interp(np.maximum(wn, Vmpk), Vk, Pk); feas[:, k] = (wn <= 0.9*Vck) & (Ph <= drain_w)
            tgt = np.array([np.max(np.where(feas[i])[0]) if feas[i].any() else 0 for i in range(n)])
        else: tgt = np.full(n, fixed_lev if policy == "fixed" else 0)
        for i in np.where(relay)[0]:
            if tgt[i] < lev[i]: lev[i] = tgt[i]; acc["lowered"] += 1; up_ok[i] = 0
            elif tgt[i] > lev[i]:
                up_ok[i] += 1
                if up_ok[i] >= (2 if policy == "auto" else 1) and E[i] > (0.5 if policy == "auto" else 0.3)*cap:
                    dz = LEVELS[tgt[i]] - LEVELS[lev[i]]; wh = climb_energy_wh(ac.mass, dz); E[i] -= wh; acc["climb_wh"] += wh; acc["climbs"] += 1; lev[i] = tgt[i]; up_ok[i] = 0
        lev[~relay] = 0
        # ---- standby relief + docking decisions (hourly)
        to = docked & (E > 0.85*cap) & (slot >= 0) & (np.linalg.norm(uv[h]) < 12.0)
        if to.any(): np.subtract.at(dock_n, dock_of[to], 1); dock_of[to] = -1; docked[to] = False
        force = np.zeros(n, bool); flyr = ~(dead | docked)
        if S:
            for i in np.where(relief_of >= 0)[0]:
                j = relief_of[i]
                if dead[j]: relief_of[i] = -1; slot[j] = -1; cls[j] = -1; continue
                if flyr[j] and np.linalg.norm(pos[j] - slot_xy[slot[i]]) < 5e3: acc["hand"] += 1; relief_of[i] = -1; slot[i] = -1; cls[i] = -1; force[i] = bool(flyr[i] and not going[i])
            busy = np.zeros(n, bool); busy[relief_of[relief_of >= 0]] = True
            needy = np.where(flyr & (slot >= 0) & ~busy & (relief_of < 0) & ~going & (E/cap < relief_soc))[0]; needy = needy[np.argsort(E[needy])]; avail = docked & (slot < 0) & (E > 0.85*cap)
            for i in needy:
                cand = np.where(avail)[0]
                if len(cand) == 0: break
                dl = np.linalg.norm(slot_xy[slot[i]] - pos[cand], axis=1); j = cand[int(np.argmax(E[cand]/cap - 0.02*dl/(9.0*3600.0)))]; avail[j] = False
                np.subtract.at(dock_n, dock_of[j:j + 1], 1); dock_of[j] = -1; docked[j] = False; relief_of[i] = j; slot[j] = slot[i]; cls[j] = cls[i]; st[j] = slot_xy[slot[i]]
        fl = ~(dead | docked | going); Vc_i = Vc_l[lev]; gale = np.linalg.norm(W_s + (prof.at(h, LEVELS[lev])[:, :] - uv[h]) if False else W_s, axis=1) > 1.05*Vc_l[0]
        dv = D_xy[None] - pos[:, None, :]; dl = np.linalg.norm(dv, axis=2) + 1e-9; gs = Vc_l[0] + np.einsum("ijk,ik->ij", dv, W_s)/dl; ok = (gs > 2.5) & ((dock_n + np.bincount(dock_of[going], minlength=ND)[:ND]) < dcap)[None, :]
        cand = np.where(ok, dl/np.maximum(gs, 0.1), np.inf); best = cand.argmin(1); trig = fl & (((E/cap) < dock_soc) | (gale & (lev == 0)) | force); sel = trig & np.isfinite(cand[np.arange(n), best]); going[sel] = True; dock_of[sel] = best[sel]
        # ---- flight substeps
        Pacc = np.zeros(n); zi = LEVELS[lev]; Wz = prof.at(h, zi) - uv[h]
        for s in range(4):
            W = Wm(pos, h) + Wz; tgt_xy = st.copy()
            if going.any(): tgt_xy[going] = D_xy[dock_of[going]]
            d = tgt_xy - pos; dist = np.linalg.norm(d, axis=1) + 1e-9; eco = ((E/cap) < 0.30) & ~going; gd = d/dist[:, None]*np.minimum(dist/1800.0, gmax)[:, None]; areq = gd - W; Vreq = np.linalg.norm(areq, axis=1) + 1e-9
            Vmp_i = Vmp_l[lev]; Vuse = np.clip(Vreq, Vmp_i, Vc_l[lev]); areq = np.where(eco[:, None], -W, areq); Vuse = np.where(eco, Vmp_i, Vuse); dirv = areq/(np.linalg.norm(areq, axis=1)[:, None] + 1e-9)
            off = dead | docked; ground = np.where(off[:, None], 0.03*W, Vuse[:, None]*dirv + W); ground[docked] = 0.0; pos = pos + ground*dt
            if going.any():
                arr = going & (np.linalg.norm(D_xy[np.maximum(dock_of, 0)] - pos, axis=1) < 3e3) & ~dead
                if arr.any(): docked[arr] = True; going[arr] = False; pos[arr] = D_xy[dock_of[arr]]; np.add.at(dock_n, dock_of[arr], 1); acc["sess"] += int(arr.sum()); lev[arr] = 0
            cl = (pos[:, 0] > coast_x(pos[:, 1]) - 20e3) & ~docked; pos[cl, 0] = (coast_x(pos[:, 1]) - 20e3)[cl]
            Pp = np.zeros(n)
            for k in range(len(LEVELS)):
                m_ = lev == k
                if m_.any(): Pp[m_] = np.interp(Vuse[m_], tabs[k][0], tabs[k][1])
            Pp = np.where(off | cl*0, 0.0, Pp); Pacc += Pp/4.0
        zf = np.clip((zi - Z_CLOUD_BASE)/(Z_CLOUD_TOP - Z_CLOUD_BASE), 0, 1); kt = np.clip(ghi[:, h]/max(cs, 1.0), 0, 1) if cs > 20 else np.ones(n); gh_ = ghi[:, h] + ((1 - kt)*cs*zf if cs > 20 else 0.0)
        load = Pacc + np.where(dead, 0.3*hotel, np.where(docked, 0.6*hotel, hotel)); net = gh_*p_area + np.where(docked, dock_charge_w, 0.0) - load; E = np.minimum(E + np.where(net > 0, 0.95*net, net), cap)
        nd = (E < 0.10*cap) & ~docked; E = np.where(nd, 0.10*cap, E); dead = np.where(nd, True, np.where(E > 0.25*cap, False, dead)); going &= ~dead; fly = ~(dead | docked)
        acc["fly"] += fly.mean(); acc["avail"] += (~dead).mean(); acc["dock"] += docked.mean(); acc["lvl"] += np.bincount(lev[fly & (cls == 1)], minlength=len(LEVELS))
        if (fly & (cls == 1)).any(): acc["alt"].append(float(zi[fly & (cls == 1)].mean())); acc["hold"].append(float(Pacc[fly & (cls == 1)].mean()))
        occ = np.zeros(n_slots, bool); ix = np.where(fly & (slot >= 0))[0]
        if len(ix): on = np.linalg.norm(pos[ix] - slot_xy[slot[ix]], axis=1) < 25e3; occ[slot[ix][on]] = True
        acc["occ"].append(float(occ.mean())); acc["line"].append(float((np.linalg.norm(T.BORDER_PTS[:, None, :] - pos[None, fly & (cls == 0), :], axis=2).min(1) <= 25e3).mean()) if (fly & (cls == 0)).any() else 0.0)
        # ---- network (licensed 2.4 GHz R2, Rician fading, horizon from real altitudes)
        P_all = np.vstack([gws, pos]); hts = np.r_[np.full(G, 40.0), np.where(docked, 10.0, zi)]; al = np.r_[np.ones(G, bool), ~dead]; hd = rng.uniform(0, 2*np.pi, G + n)
        snr, dd, _ = RM.link_matrix(P_all, hd, cfg2, rng, tx=v2_tx, fading=True); A = (snr >= RM.MCS_SNR[0]) & (dd <= T.hz(hts[:, None], hts[None, :])) & al[:, None] & al[None, :]; np.fill_diagonal(A, False); A[:G, :G] = True
        _, lab = connected_components(csr_matrix(A), directed=False); reach = lab == lab[0]; acc["route"].append(float((reach[G:] & fly).sum()/max(fly.sum(), 1)))
        if h % 6 == 0:
            dist_ = shortest_path(csr_matrix(A & ~np.eye(G + n, dtype=bool)), method="D", unweighted=True, directed=False, indices=np.arange(G)).min(0)[G:]; m_ = fly & np.isfinite(dist_)
            if m_.any(): acc["hops"].append(float(dist_[m_].mean()))
    hh = float(hours); yr = 8760.0/hh; out = dict(layout=layout, policy=policy if policy == "auto" else "fixed %d m" % z_fixed, relay_km=relay_km, n_slots=n_slots, n_line=int((cls_slot == 0).sum()), n_relay=int((cls_slot == 1).sum()), n_standby=S, fleet=n,
        flying=acc["fly"]/hh, available=acc["avail"]/hh, docked=acc["dock"]/hh, slot_occupancy=float(np.mean(acc["occ"])), route_share=float(np.mean(acc["route"])), line_cov=float(np.mean(acc["line"])), mean_hops=float(np.mean(acc["hops"])) if acc["hops"] else None,
        relay_mean_alt_m=float(np.mean(acc["alt"])) if acc["alt"] else None, relay_hold_power_w=float(np.mean(acc["hold"])) if acc["hold"] else None, climbs_per_relay_year=acc["climbs"]/max(int((cls_slot == 1).sum()), 1)*yr, climb_kwh_per_relay_year=acc["climb_wh"]/1e3/max(int((cls_slot == 1).sum()), 1)*yr,
        forced_descents_per_year=acc["lowered"]*yr, dock_sessions_per_drone_year=acc["sess"]/n*yr, relief_handoffs=acc["hand"], relay_time_at_level={str(int(z)): float(v/max(acc["lvl"].sum(), 1)) for z, v in zip(LEVELS, acc["lvl"])})
    return out
if __name__ == "__main__":
    ac = T.make_ac(12, 18, 14, "eoir"); print(json.dumps(spacing_table(), indent=0)[:900]); print("climb energy to 2000 m ideal %.0f Wh, with eta %.2f: %.0f Wh; to 3000 m %.0f Wh" % (climb_energy_wh(ac.mass, 2000, 1.0), ETA_CLIMB, climb_energy_wh(ac.mass, 2000), climb_energy_wh(ac.mass, 3000)))
    t = time.time(); r = run_layer(ac, hours=200, h0=3700); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "relay_time_at_level"}, round(time.time() - t), "s")
