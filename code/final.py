import json, pickle, numpy as np
from fastsim import *; from siteconf import *
N=24
F={"base":forcing(N,31,False),"stress":forcing(N,32,True)}
def curve(tag):
    r=pickle.load(open(f"soar2_{tag}.pkl","rb")); W=sorted(k for k in r if r[k]["ok"]); return np.array(W,float),np.array([max(r[k]["Pmean_W"],0) for k in W])
cn=curve("neutral"); cs=curve("stable")
cn=(cn[0][np.argsort(cn[0])],cn[1][np.argsort(cn[0])]); cs=(cs[0][np.argsort(cs[0])],cs[1][np.argsort(cs[0])])
designs={
 "Infographic as drawn (30 kg, 6 m, AR20, 8 kg batt)": Aircraft(name="info",mass=30,span=6,AR=20,CD0=TECH["CD0"],eta_prop=TECH["eta_prop"],solar_eff=TECH["solar_eff"],solar_cover=TECH["solar_cover"],batt_kg=8,batt_wh_kg=TECH["batt_wh_kg"],hotel_w=HOTEL_W),
 "Best 5-8 m class (8 m, AR20, 6 kg batt)": airframe(8,20,6),
 "12-14 kg class (7 m, AR20, 4 kg batt)": airframe(7,20,4),
 "PRIME-OW1 (12 m, AR18, 14 kg batt)": airframe(12,18,14),
}
out={}
for nm,ac in designs.items():
    rec=dict(mass=ac.mass,span=ac.span,AR=ac.AR,S=ac.S,batt_kg=ac.batt_kg,Pmin=float(ac.p_level()[0]),Vmp=float(ac.p_level()[1]))
    for sc,(w,g) in F.items():
        for lab,so in (("nosoar",None),("soar_neutral",cn),("soar_stable",cs)):
            if lab!="nosoar" and "PRIME" not in nm: continue
            r=run(ac,w,g,soar=so); m=metrics(r); rec.update({f"{sc}_{lab}_{k}":v for k,v in m.items()})
            if lab=="nosoar" and "PRIME" in nm and sc=="stress": np.save("prime_soc_stress.npy",r["soc"][0]); np.save("prime_hold_stress.npy",r["hold"][0]); np.save("prime_w_stress.npy",F["stress"][0][0])
    out[nm]=rec
    print(nm, {k:round(v,4) if isinstance(v,float) else v for k,v in rec.items() if "nosoar_surv_mean" in k or "nosoar_hold_mean" in k or k in("mass","Pmin")},flush=True)
p=designs["PRIME-OW1 (12 m, AR18, 14 kg batt)"]
print("PRIME stress survival min/mean/p10 nosoar:",out["PRIME-OW1 (12 m, AR18, 14 kg batt)"]["stress_nosoar_surv_min"],out["PRIME-OW1 (12 m, AR18, 14 kg batt)"]["stress_nosoar_surv_mean"])
for lab in ("soar_neutral","soar_stable"):
    print(lab,{k:round(v,4) for k,v in out["PRIME-OW1 (12 m, AR18, 14 kg batt)"].items() if k.startswith("stress_"+lab) and ("surv_mean" in k or "hold_mean" in k)})
w=F["base"][0]; print("hours W10>=14 per yr:",float((w10_from_w100(w)>=14).mean()*8760), "hours W100>14.5:",float((w>14.5).mean()*8760))
json.dump(out,open("final_results.json","w"),indent=1)
