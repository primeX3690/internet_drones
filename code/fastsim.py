"""Vectorised-over-seeds year simulation at the 9.5N site. Hourly steps.
Power policy: hold station (airspeed >= wind) when affordable, else drift at min-power speed."""
import numpy as np
from math import gamma
from scipy.stats import norm
from aircraft import *
from siteconf import *

H = 8760
def _ar1(rng, n, tau):
    a = np.exp(-1 / tau); z = np.empty((n, H)); z[:, 0] = rng.normal(size=n)
    e = rng.normal(size=(n, H)) * np.sqrt(1 - a * a)
    for i in range(1, H): z[:, i] = a * z[:, i - 1] + e[:, i]
    return z

def forcing(n, seed, monsoon_stress=False, common_wind=None):
    rng = np.random.default_rng(seed)
    t = np.arange(H); doy = (t // 24) % 365 + 1; hr = t % 24 + 0.5
    c = WEIBULL_SCALE = W100_MEAN / gamma(1 + 1 / WEIBULL_K)
    seas = 1 + 0.25 * np.cos(2 * np.pi * (doy - 200) / 365.0)         # SW-monsoon peak ~ day 200
    w = c * seas * (-np.log(1 - np.clip(norm.cdf(_ar1(rng, n, 30.0)), 0, 0.999999))) ** (1 / WEIBULL_K)
    clear = solar_clear_w_m2(LAT, doy, hr)
    cf_mean = IRR_MEAN / clear_mean_24h()
    cf = np.clip(cf_mean + 0.22 * _ar1(rng, n, 18.0), 0.05, 1.0)
    if monsoon_stress:
        jjas = (doy >= 152) & (doy <= 273); cf = cf * np.where(jjas, 0.70, 1.0)   # not renormalised: genuinely worse
    return w, clear[None, :] * cf

def power_table(ac):
    V = np.linspace(8, 40, 700); P = ac.p_level(V)   # V>=8 m/s: ~1.15 Vs margin for PRIME-OW1
    Vmp = V[np.argmin(P)]; return V, P, Vmp, float(P.min())

def run(ac, w, ghi, policy="aware", floor=0.10, Pcap=300.0, gust=1.5, soc0=0.9, soar=None, charge_mask=None, vfloor=None):
    n = w.shape[0]; V, P, Vmp, Pmin = power_table(ac)
    fin = np.isfinite(P); V, P = V[fin], P[fin]
    imin = np.argmin(P)
    # speed attainable at Pcap on the high-speed branch
    hi = np.where((P <= Pcap) & (np.arange(len(P)) >= imin))[0]; Vcap = V[hi[-1]] if len(hi) else Vmp
    p_sol = ghi * ac.solar_area * ac.solar_eff * 0.90          # + MPPT/charge path
    cap = ac.batt_wh; E = np.full(n, soc0 * cap)
    alive = np.ones((n, H), bool); hold = np.zeros((n, H), bool); socs = np.zeros((n, H), np.float32)
    for i in range(H):
        soc = E / cap
        Vw = np.minimum(w[:, i] + gust, Vcap)
        Vuse = np.maximum(Vmp, Vw)
        if vfloor is not None: vf = np.interp(w[:, i], vfloor[0], vfloor[1])
        if policy == "aware": Vuse = np.where(soc < 0.35, Vmp, Vuse)
        if vfloor is not None: Vuse = np.maximum(Vuse, vf)
        Pp = np.interp(Vuse, V, P)
        h = Vuse >= w[:, i]
        if soar is not None:   # soar=(W10grid, Pgrid): gale-only soaring mode, station is lost (drifts at ~wind speed)
            w10 = w10_from_w100(w[:, i]); us = w10 >= soar[0][0]
            Pp = np.where(us, np.minimum(Pp, np.interp(w10, soar[0], soar[1])), Pp); h = h & ~us
        net = p_sol[:, i] - (Pp + ac.hotel_w)
        if charge_mask is not None: net = np.where((net > 0) & charge_mask[:, i], 0.0, net)   # charging inhibited (battery too hot)
        E = np.minimum(E + np.where(net > 0, 0.95 * net, net), cap)
        dead = E < floor * cap
        E = np.where(dead, floor * cap, E)
        alive[:, i] = ~dead; hold[:, i] = h & ~dead; socs[:, i] = E / cap
    return dict(alive=alive, hold=hold, soc=socs, Pmin=Pmin, Vmp=Vmp, Vcap=Vcap)

def metrics(r):
    a = r["alive"].mean(axis=1); h = r["hold"].mean(axis=1)
    return dict(surv_mean=float(a.mean()), surv_p10=float(np.percentile(a, 10)), surv_min=float(a.min()),
                hold_mean=float(h.mean()), hold_p10=float(np.percentile(h, 10)), minsoc=float(r["soc"].min()))
