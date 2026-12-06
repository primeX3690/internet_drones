"""SwarmOS-style corridor mesh sim + charging-buoy rotation + buoy energy model (9.5N Arabian Sea)."""
import json, pickle, numpy as np
from math import log10, sqrt, ceil
from fastsim import *; from siteconf import *

# ---------- link budget ----------
def link_range_km(f_mhz, bw_hz, tx_dbm=TX_DBM, g_dbi=5.0, nf_db=6.0, snr_db=10.0, fade_db=10.0, alt_m=100.0):
    sens = -174 + 10*log10(bw_hz) + nf_db + snr_db
    fspl_max = tx_dbm + 2*g_dbi - fade_db - sens
    d_km = 10**((fspl_max - 32.44 - 20*log10(f_mhz))/20)
    horizon = 2*3.57*sqrt(alt_m)          # two 100 m platforms (k=4/3 earth)
    return min(d_km, horizon), d_km, horizon
LINKS={}
for f in (900, 2400):
    for bw,lab in ((125e3,"125 kHz (~LoRa/telemetry)"),(1e6,"1 MHz (~1-2 Mbps)"),(5e6,"5 MHz (~5-10 Mbps)")):
        LINKS[f"{f} MHz, {lab}"]=link_range_km(f,bw)
for k,v in LINKS.items(): print(f"{k:38s} usable range {v[0]:5.1f} km (FSPL-limited {v[1]:.1f}, horizon {v[2]:.1f})")

# ---------- buoy energy model ----------
def buoy_gen(w10, doy, hr, cf, solar_m2=4.0, vawt_m2=2.0):
    ghi=solar_clear_w_m2(LAT,doy,hr)*cf
    p_sol=ghi*solar_m2*0.20*0.9
    v=0.9*w10                                  # hub ~3-5 m
    cp=np.where((v>3)&(v<25),0.25,0.0); p_w=np.minimum(0.5*RHO*vawt_m2*v**3*cp, 1500.0)
    return p_sol, p_w
if __name__=="__main__":
    rng_seed=41; wB,gB=forcing(1,rng_seed,False); wS,gS=forcing(1,rng_seed+1,True)
    t=np.arange(H); doy=(t//24)%365+1; hr=t%24+0.5
    cf_b=np.clip(gB[0]/np.maximum(solar_clear_w_m2(LAT,doy,hr),1e-6),0,1)
    ps,pw=buoy_gen(w10_from_w100(wB[0]),doy,hr,np.where(solar_clear_w_m2(LAT,doy,hr)>20,cf_b,0))
    buoy=dict(solar_mean_W=float(ps.mean()),wind_mean_W=float(pw.mean()),total_mean_W=float((ps+pw).mean()),
              total_p10_day_Wh=float(np.percentile((ps+pw).reshape(-1,24).sum(1),10)),
              wind_capacity_factor=float(pw.mean()/1500.0))
    print("BUOY (4 m2 PV + 2 m2 VAWT):",{k:round(v,1) for k,v in buoy.items()})
    # ---------- fleet / mesh sim ----------
    ac=airframe(12,18,14); Vt,Pt,Vmp,Pmin=power_table(ac); fin=np.isfinite(Pt); Vt,Pt=Vt[fin],Pt[fin]
    imin=np.argmin(Pt); hi=np.where((Pt<=300)&(np.arange(len(Pt))>=imin))[0]; Vcap=Vt[hi[-1]]
    r=pickle.load(open("soar2_neutral.pkl","rb")); Wg=np.array(sorted(k for k in r if r[k]["ok"]),float); Pg=np.array([max(r[int(k)]["Pmean_W"],0) for k in Wg])
    soar=(Wg,Pg)
    spacing=0.8*LINKS["2400 MHz, 1 MHz (~1-2 Mbps)"][0]; L=300.0; S=int(ceil(L/spacing))
    print("corridor",L,"km spacing",round(spacing,1),"km stations",S)
    res=[]
    for scen,(w,g) in (("base",(wB,gB)),("stress",(wS,gS))):
        for rr in (1,2,3):
            n=S*rr; rng=np.random.default_rng(100+rr)
            _,gx=forcing(n,200+rr,scen=="stress") if False else forcing(n,200+rr,scen=="stress")
            ghi=0.8*g[0][None,:]+0.2*gx
            wc=np.repeat(w[:1],n,axis=0)
            R=run(ac,wc,ghi,soar=soar)
            hold=R["hold"].reshape(S,rr,H).any(axis=1)          # station occupied by >=1 own drone
            for buoy_spares in (False,True):
                up=hold.copy()
                if buoy_spares:
                    G=5; cap=ac.batt_wh
                    for gi in range(0,S,G):
                        idx=list(range(gi,min(gi+G,S))); E=0.9*cap; at=-1; bank=5000.0; ret_h=0
                        for i in range(H):
                            ps_i,pw_i=ps[i],pw[i]; gen=ps_i+pw_i
                            wi=w[0,i]; Vh=min(wi+1.5,Vcap); Ph=np.interp(max(Vmp,Vh),Vt,Pt)+ac.hotel_w; can=(max(Vmp,Vh)>=wi)
                            if at<0:                                  # docked: charge from bank/gen
                                chg=min(800.0, gen+max(bank,0)/1.0); E=min(cap,E+0.95*chg); bank=min(10000.0,bank+gen-chg)
                                down=[s for s in idx if not hold[s,i]]
                                if down and can and E>0.6*cap and i>0: at=down[0]; ret_h=0
                            else:
                                if can: E-=Ph+0.0
                                ret_h+=1
                                if ret_h>1 and can and E>0.25*cap: up[at,i]=True
                                if (not can) or E<0.25*cap or hold[at,i] and ret_h>2 or all(hold[s,i] for s in idx): at=-1
                else:
                    pass
                rngl=np.random.default_rng(7)
                pairs=rr*rr
                hop_ok=(rngl.random((S,H,pairs))>0.005).any(axis=2)      # per-hop link failure p=0.5%/pair-hour
                node_ok=up
                ok=node_ok&hop_ok
                e2e=ok.all(axis=0).mean()
                # reach from shore: number of consecutive up stations from station 0 / S
                reach=np.cumprod(ok,axis=0).sum(axis=0).mean()/S
                res.append(dict(scenario=scen,drones_per_station=rr,fleet=n,buoy_spares=buoy_spares,
                                station_up_mean=float(node_ok.mean()),e2e_corridor_availability=float(e2e),mean_reach_fraction=float(reach)))
                print(f"{scen:6s} r={rr} fleet={n:3d} spares={buoy_spares!s:5s} station-up {node_ok.mean():.3f}  E2E {e2e:.3f}  reach {reach:.3f}",flush=True)
    # ---------- buoy-dock sortie model for small airframe ----------
    sm=airframe(8,20,6); Vt2=np.linspace(7,40,500); P2=sm.p_level(Vt2); Ph=float(np.interp(10.5,Vt2,np.where(np.isfinite(P2),P2,1e9)))+sm.hotel_w
    sortie_h=0.75*sm.batt_wh/Ph; turn_h=0.75*sm.batt_wh/(0.95*500.0)
    dock=dict(mass=sm.mass,Phold_W=Ph,sortie_h_nosolar=sortie_h,turnaround_h_at_500W=turn_h,
              drones_per_station=(sortie_h+turn_h)/sortie_h, buoy_energy_per_cycle_Wh=0.75*sm.batt_wh,
              buoy_cycles_per_day_mean=buoy["total_mean_W"]*24/(0.75*sm.batt_wh/0.95))
    print("DOCK model (8 m / 14 kg class):",{k:round(v,2) for k,v in dock.items()})
    json.dump(dict(links={k:list(v) for k,v in LINKS.items()},buoy=buoy,mesh=res,dock=dock,corridor=dict(L_km=L,spacing_km=spacing,stations=S)),open("mesh_buoy_results.json","w"),indent=1)
