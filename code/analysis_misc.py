import json, numpy as np, os
from math import log10, sqrt, log2
from fastsim import *; from siteconf import *
out={}
# ---------------- antenna / data-rate trade ----------------
ANT={"omni 5 dBi (baseline)":5.0,"sector 10 dBi":10.0,"patch 14 dBi (wing-tip pair)":14.0,"steerable 20 dBi (+0.6 kg)":20.0}
rows=[]
for f in (900,2400,5800):
  for an,g in ANT.items():
    for bw,eff,lab in ((125e3,1.0,"0.13 Mbps"),(1e6,1.5,"1.5 Mbps"),(5e6,1.5,"7.5 Mbps"),(20e6,2.0,"40 Mbps")):
        sens=-174+10*log10(bw)+6+(10 if eff<=1.5 else 14)
        fspl=TX_DBM+2*g-10-sens; d=10**((fspl-32.44-20*log10(f))/20); d=min(d,71.4)
        rows.append(dict(freq_mhz=f,antenna=an,rate=lab,rate_mbps=eff*bw/1e6,range_km=round(d,1),hops_300km=int(np.ceil(300/(0.85*d)))))
out["antenna_trade"]=rows
for r in rows:
    if r["freq_mhz"]==2400 and r["rate"] in("7.5 Mbps","40 Mbps"): print("2.4GHz",r["antenna"],r["rate"],r["range_km"],"km",r["hops_300km"],"hops")
# ---------------- gust-load analysis ----------------
ac=airframe(12,18,14); WS=ac.mass*G/ac.S; a=2*np.pi*ac.AR/(ac.AR+2); c=ac.span/ac.AR
mu=2*WS/(RHO*c*G*a); Kg=0.88*mu/(5.3+mu)
g_rows=[]; Vt,Pt,Vmp,Pmin=power_table(ac)
for U in (6,9,12,15,18,22):
    V=min(max(U+1.5,Vmp),14.3); sw=0.06*U
    dn=lambda ug: RHO*V*a*Kg*ug/(2*WS)
    cl=ac.mass*G/(0.5*RHO*V**2*ac.S)
    g_rows.append(dict(W100=U,V_air=V,sigma_w=sw,dn_rms=dn(sw),n_peak_4sigma=1+4*dn(sw),CL_trim=cl,CL_peak=cl*(1+4*dn(sw)),dn_squall10=dn(10.0)))
out["gust"]=g_rows; out["gust_params"]=dict(WS=WS,a=a,Kg=Kg,mu=mu)
for r in g_rows: print("gust",{k:round(v,2) for k,v in r.items()})
# airspeed floor so that CL_trim + 3*dCL(gust sigma) <= 1.1 ; dCL = a*Kg*sw/V
Ws=np.linspace(0,26,53); vf=[]
for U in Ws:
    sw=0.06*U
    for V in np.linspace(8,16,200):
        cl=ac.mass*G/(0.5*RHO*V**2*ac.S)
        if cl+3*a*Kg*sw/V<=1.10: break
    vf.append(V)
out["vfloor"]=dict(W=Ws.tolist(),V=vf)
# ---------------- battery thermal ----------------
N=24; Fb=forcing(N,61,True); w,g=Fb
t=np.arange(H); hr=t%24+0.5
Tamb=29.0+2.5*np.sin(2*np.pi*(hr-9)/24)                      # tropical sea-level air, C
cf=np.clip(g/np.maximum(solar_clear_w_m2(LAT,(t//24)%365+1,hr)[None,:],1.0),0,1)
Tbay=Tamb[None,:]+14.0*(g/1000.0)/0.8                         # closed fuselage bay solar soak (assumed 14 K at 800 W/m2)
Vh=np.minimum(np.maximum(w+1.5,Vmp),14.3); Pp=np.interp(Vh,Vt[np.isfinite(Pt)],Pt[np.isfinite(Pt)])
heat=0.03*(Pp+ac.hotel_w)+0.05*np.maximum(g*ac.solar_area*ac.solar_eff*0.9-(Pp+ac.hotel_w),0)
Tp=Tbay.copy(); T=Tbay[:,0].copy(); C=14*900.0; hA=10.0*0.8
for i in range(H):
    T=T+(heat[:,i]-hA*(T-Tbay[:,i]))*3600/C if False else Tbay[:,i]+(T-Tbay[:,i])*np.exp(-hA*3600/C)+heat[:,i]/hA*(1-np.exp(-hA*3600/C)); Tp[:,i]=T
hot=Tp>45.0
out["thermal"]=dict(Tmax=float(Tp.max()),Tmean=float(Tp.mean()),hours_over_45C_per_yr=float(hot.mean()*8760),heat_peak_W=float(heat.max()))
print("thermal",out["thermal"])
F2=forcing(N,62,True)
def met(**kw): m=metrics(run(ac,*F2,**kw)); return dict(aloft=m["surv_mean"],aloft_min=m["surv_min"],hold=m["hold_mean"])
Tp_mask=hot[:, :]
out["effects"]=dict(baseline=met(),thermal_charge_inhibit=met(charge_mask=Tp_mask),gust_airspeed_floor=met(vfloor=(np.array(Ws),np.array(vf))),both=met(charge_mask=Tp_mask,vfloor=(np.array(Ws),np.array(vf))))
for k,v in out["effects"].items(): print(k,{a:round(b,4) for a,b in v.items()})
json.dump(out,open("misc_results.json","w"),indent=1)
# ---------------- synthetic datasets (clearly synthetic) ----------------
os.makedirs("synthetic_data",exist_ok=True)
from swarm_cov import wind_dir_series
wsp=F2[0][0]; uv=wind_dir_series(62)
dir_from=(np.degrees(np.arctan2(-uv[:,0]*-1, uv[:,1]))+180)%360   # uX=-east -> east=-uX
east=-uv[:,0]; north=uv[:,1]; dir_from=(np.degrees(np.arctan2(east,north))+180)%360
with open("synthetic_data/wind_100m_9.5N_synthetic_year.csv","w") as f:
    f.write("hour,wind_speed_100m_ms,wind_from_deg,ghi_Wm2_cloudy\n")
    for i in range(0,H): f.write(f"{i},{wsp[i]:.2f},{dir_from[i]:.0f},{F2[1][0][i]:.0f}\n")
open("synthetic_data/payload_power_budget.csv","w").write("""item,avg_power_W,mass_kg,basis
UHF/ISM radio PA (1 W Tx, 35% eff),2.9,0.15,assumed from 30 dBm requirement
SDR modem/baseband + mesh CPU,4.0,0.10,representative embedded SDR
Flight computer + autopilot + IMU/GNSS,6.0,0.20,representative Linux SBC + autopilot
AIS receiver + ADS-B receiver,1.0,0.10,representative
EO/IR gimbal camera (25% duty),3.75,0.60,representative
Heater/thermal/misc,3.0,0.10,assumed
Antennas + cabling,0,0.40,assumed
""")
open("synthetic_data/cell_battery_datasheet.csv","w").write("""item,spec,value,note
Li-ion 21700 high-energy cell,cell Wh/kg,260,representative (not a specific datasheet)
Li-ion pack from above,pack Wh/kg,200,pack 77% of cell
Silicon-anode Li-ion cell,cell Wh/kg,400,representative of newest high-energy cells
Silicon-anode pack,pack Wh/kg,300-350,assumed pack 75-87%
Li-ion charge temperature limit,C,0-45,typical
Flexible high-efficiency solar cell module,efficiency,0.22-0.24,representative
Solar module areal mass,kg/m2,0.45,assumed
Motor+ESC+prop,eta,0.70,assumed
""")
