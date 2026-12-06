"""Radio model v2: OFDM MCS table (replaces the Shannon*0.6 formula), 8-sector switched-beam antenna pattern, co-channel interference (SINR),
half-duplex time sharing + MAC efficiency, Rician fading, and the Indian licence-exempt EIRP cap.
Everything is vectorised over the active (tree) links of one hour."""
import numpy as np
# 802.11a/OFDM class: minimum SNR (dB) and spectral efficiency (b/s/Hz incl. OFDM overhead) = 6,9,12,18,24,36,48,54 Mb/s per 20 MHz
MCS_SNR = np.array([5.0, 6.0, 8.0, 10.0, 13.0, 17.0, 21.0, 22.0]); MCS_EFF = np.array([0.30, 0.45, 0.60, 0.90, 1.20, 1.80, 2.40, 2.70])
def mcs_rate(snr_db, bw):
    i = np.searchsorted(MCS_SNR, snr_db, side="right") - 1
    return np.where(i >= 0, bw*MCS_EFF[np.clip(i, 0, None)], 0.0)
def fspl(d_m, f_mhz): return 32.44 + 20*np.log10(f_mhz) + 20*np.log10(np.maximum(d_m/1000.0, 0.1))
NOISE = lambda bw, nf=6.0: -174 + 10*np.log10(bw) + nf
# Radio configurations. R2 = 2.4 GHz, 5 MHz, 8-sector switched beam (14 dBi per sector, 45 deg HPBW => <=3 dB crossover scalloping).
# R1 = 865-867 MHz class omni; NOTE India's licence-exempt 865-867 MHz rule limits carrier bandwidth to 200 kHz, so 1 MHz needs a licence.
RADIO2 = {"R1": dict(f=900.0, bw=1e6, g=5.0, sectors=0, hpbw=360.0, K=3, tx=30.0, access=900.0),
          "R2": dict(f=2400.0, bw=5e6, g=14.0, sectors=8, hpbw=45.0, K=4, tx=30.0, access=2400.0)}
EIRP_CAP_DBM = 36.0      # GSR 45(E) 2.4 GHz outdoor: sources quote 30 dBm Tx / 36 dBm EIRP -> tx is reduced when antenna gain is high
def tx_power(cfg, cap=True): return min(cfg["tx"], EIRP_CAP_DBM - cfg["g"]) if cap else cfg["tx"]
def ang_diff(a, b): return np.abs((a - b + np.pi) % (2*np.pi) - np.pi)
def pattern_db(delta_rad, hpbw_deg):
    """Parabolic main-lobe pattern: -3 dB at HPBW/2, floor at -25 dB (side lobes)."""
    return -np.minimum(12.0*(np.degrees(delta_rad)/hpbw_deg)**2, 25.0)
def sector_offset(phi, heading, sectors):
    """Angle between direction phi and the nearest sector boresight of an antenna whose sector grid is rotated by heading."""
    if sectors == 0: return np.zeros_like(phi)
    w = 2*np.pi/sectors; r = (phi - heading) % w; return np.minimum(r, w - r)
def link_matrix(P, heading, cfg, rng, sigma_deg=6.0, tx=None, margin=6.0, rician_k_db=10.0, fading=True):
    """SNR (dB) of every pair using the best sector at both ends, pointing error and Rician fade. Returns (snr_db, loss_db)."""
    m = len(P); d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2); phi = np.arctan2(P[None, :, 1] - P[:, None, 1], P[None, :, 0] - P[:, None, 0])
    tx = tx_power(cfg) if tx is None else tx
    if cfg["sectors"]:
        off = sector_offset(phi, heading[:, None], cfg["sectors"]) + np.radians(np.abs(rng.normal(0, sigma_deg, (m, m))))
        gi = cfg["g"] + pattern_db(off, cfg["hpbw"]); g = gi + gi.T
    else: g = np.full((m, m), 2*cfg["g"])
    snr = tx + g - fspl(d, cfg["f"]) - NOISE(cfg["bw"]) - margin
    if fading:
        K = 10**(rician_k_db/10); h = np.sqrt(K/(K + 1)) + (rng.normal(size=(m, m)) + 1j*rng.normal(size=(m, m)))*np.sqrt(0.5/(K + 1))
        fade = 10*np.log10(np.maximum(np.abs(h)**2, 1e-4)); fade = np.triu(fade, 1); fade = fade + fade.T; snr = snr + fade
    return snr, d, phi
def edge_capacity(P, heading, parent, depth, G, cfg, snr_db, phi, d, duty=0.5, mac_eff=0.7, gw_radios=4, tx=None, margin=6.0):
    """Capacity (bit/s) of every tree link (parent[v] -> v). Includes: planned channelisation (channel = tree depth mod K), co-channel interference
    from all other active links (SINR, duty = 0.5/deg of the transmitting node), half-duplex time sharing between the links of one node
    (gateways have gw_radios radios), and MAC efficiency (ACK, guard times, scheduling). parent[v] = -1 for unreached nodes.
    Returns cap[v] for every node (0 for gateways/unreached)."""
    m = len(P); tx = tx_power(cfg) if tx is None else tx; v = np.where(parent >= 0)[0]; v = v[v >= G]; p = parent[v]; E = len(v)
    cap = np.zeros(m)
    if E == 0: return cap
    deg = np.bincount(np.r_[v, p], minlength=m).astype(float)
    T = np.r_[p, v]; R = np.r_[v, p]; N2 = 2*E; chan = np.r_[depth[v], depth[v]].astype(int) % cfg["K"]
    if cfg["sectors"]:
        w = 2*np.pi/cfg["sectors"]
        beam_c = np.round((phi[T, R] - heading[T])/w)*w + heading[T]                               # tx beam centre = sector nearest the partner
        rbeam_c = np.round((phi[R, T] - heading[R])/w)*w + heading[R]                              # rx beam centre
        g_t = cfg["g"] + pattern_db(ang_diff(phi[T[:, None], R[None, :]], beam_c[:, None]), cfg["hpbw"])     # [t, r]: gain of tx t toward rx node of link r
        g_r = cfg["g"] + pattern_db(ang_diff(phi[R[None, :], T[:, None]], rbeam_c[None, :]), cfg["hpbw"])    # gain of rx beam of link r toward tx node of link t
        g_des = 2*cfg["g"] + pattern_db(ang_diff(phi[T, R], beam_c), cfg["hpbw"]) + pattern_db(ang_diff(phi[R, T], rbeam_c), cfg["hpbw"])
    else:
        g_t = np.full((N2, N2), cfg["g"]); g_r = g_t; g_des = np.full(N2, 2*cfg["g"])
    Pint = tx + g_t + g_r - fspl(d[T[:, None], R[None, :]], cfg["f"])
    act = (T[:, None] != T[None, :]) & (T[:, None] != R[None, :]) & (R[:, None] != R[None, :]) & (chan[:, None] == chan[None, :])
    dutyk = duty/np.maximum(deg[T], 1.0)
    I = (10**(Pint/10)*act*dutyk[:, None]).sum(axis=0)                                             # mW at the receiver of each directed link
    fade = snr_db[T, R] - (tx + g_des - fspl(d[T, R], cfg["f"]) - NOISE(cfg["bw"]) - margin)        # fade/pointing-error already in snr_db
    S = tx + g_des - fspl(d[T, R], cfg["f"]) + fade
    sinr = S - 10*np.log10(10**(NOISE(cfg["bw"])/10) + I) - margin
    r_dir = mcs_rate(sinr, cfg["bw"]); r_edge = np.minimum(r_dir[:E], r_dir[E:])
    dp = np.where(p < G, np.ceil(deg[p]/gw_radios), deg[p]); share = 1.0/np.maximum(np.maximum(dp, deg[v]), 1.0)
    cap[v] = r_edge*mac_eff*share
    return cap
