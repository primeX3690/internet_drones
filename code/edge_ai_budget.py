"""Onboard edge-AI budget: can a heavy YOLO run on a 20 W-hotel-load solar drone? Compute-bound latency estimate (ASSUMED utilisation), module power, duty-cycled average power,
and the effect on flying time in the heavy-monsoon window. python edge_ai_budget.py -> ../results/edge_ai_budget.json
Model GFLOPs/mAP: Ultralytics YOLOv8 (640 px, COCO) published values. Module TOPS/power: NVIDIA Jetson Orin family public specs (sparse INT8 TOPS; dense taken as half). Utilisation 25 % is an assumption."""
import json
from dataclasses import replace
import theater as T
MODELS = {"YOLOv8n": (8.7, 37.3), "YOLOv8s": (28.6, 44.9), "YOLOv8m": (78.9, 50.2), "YOLOv8l": (165.2, 52.9), "YOLOv8x": (257.8, 53.9)}       # (GFLOPs, COCO mAP50-95)
MODULES = {"Orin Nano 8GB": dict(tops_sparse=40.0, w=15.0, kg=0.25), "Orin NX 16GB": dict(tops_sparse=100.0, w=25.0, kg=0.30), "AGX Orin 64GB": dict(tops_sparse=275.0, w=40.0, kg=0.70)}
UTIL = 0.25
def latency_ms(model, module): g, _ = MODELS[model]; return g*1e9/(MODULES[module]["tops_sparse"]/2*1e12*UTIL)*1e3
def avg_power(module, duty): return MODULES[module]["w"]*duty + 3.0*(1 - duty)                           # idle module 3 W
CASES = [("none (EO/IR + AIS only)", None, None, 0.0), ("YOLOv8s on Orin Nano, cued 15 % duty", "YOLOv8s", "Orin Nano 8GB", 0.15), ("YOLOv8x on Orin NX, continuous", "YOLOv8x", "Orin NX 16GB", 1.0), ("YOLOv8x on AGX Orin, continuous", "YOLOv8x", "AGX Orin 64GB", 1.0)]
if __name__ == "__main__":
    ac0 = T.make_ac(12, 18, 14, "eoir"); out = []
    for name, m, mod, duty in CASES:
        if m is None: ac = ac0; row = dict(case=name, avg_w=0.0, latency_ms=None, fps=None, map=None, kg=0.0)
        else: w = avg_power(mod, duty); ac = replace(ac0, hotel_w=ac0.hotel_w + w, mass=ac0.mass + MODULES[mod]["kg"]); l = latency_ms(m, mod); row = dict(case=name, avg_w=round(w, 1), latency_ms=round(l, 1), fps=round(1000/l, 1), map=MODELS[m][1], kg=MODULES[mod]["kg"])
        r = T.run_year(ac, 600, True, v2=True, eirp_cap=False, dock=True, coast_mode="standoff", hours=1500, h0=3700, dag=False); row.update(hotel_total_w=round(ac.hotel_w, 1), flying=round(r["aloft"], 3), available=round(r["available"], 3), line_cov=round(r["border"]["line_cov_mean"], 3), dark_seen=round(r["border"]["dark"]["observed"], 3)); out.append(row); print(row, flush=True)
    json.dump(out, open("../results/edge_ai_budget.json", "w"), indent=1)
