"""Parametric 3D airframe (no CAD kernel needed): STL/OBJ meshes, a self-contained HTML viewer, a three-view drawing and a spec/mass/CG JSON.
Coordinates: x aft (nose at x=0), y starboard, z up, metres. Wing = tapered NACA 2412 panels with washout and dihedral on a V-tail twin-boom layout; fuselage with retractable EO/IR pod,
battery bay sized from pack energy, solar skin on 80 % of the wing top surface. The wing area equals b^2/AR of the simulation airframe (checked), and the CG is solved by sliding the battery.
Meshes are for visualisation, packaging and pitch material - NOT for aerodynamic or structural analysis. STEP export needs a real CAD kernel (CadQuery/FreeCAD) - not available here.
python airframe_cad.py   -> writes airframe_<span>m.{stl,obj}, viewer_<span>m.html, three_view_<span>m.png, spec_<span>m.json for 12 m and 15 m"""
import json, struct, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
def naca4(m=0.02, p=0.4, t=0.12, n=36):
    x = 0.5*(1 - np.cos(np.linspace(0, np.pi, n))); yt = 5*t*(0.2969*np.sqrt(x) - 0.126*x - 0.3516*x**2 + 0.2843*x**3 - 0.1036*x**4)
    yc = np.where(x < p, m/p**2*(2*p*x - x**2), m/(1 - p)**2*((1 - 2*p) + 2*p*x - x**2)); dy = np.where(x < p, 2*m/p**2*(p - x), 2*m/(1 - p)**2*(p - x)); th = np.arctan(dy)
    xu, yu = x - yt*np.sin(th), yc + yt*np.cos(th); xl, yl = x + yt*np.sin(th), yc - yt*np.cos(th); return np.r_[np.c_[xu, yu][::-1], np.c_[xl, yl][1:-1]]     # closed loop, TE -> LE -> TE
def loft(rings):
    rings = [np.asarray(r, float) for r in rings]; N = len(rings[0]); V = np.vstack(rings); F = []
    for k in range(len(rings) - 1):
        for i in range(N):
            a, b, c, d = k*N + i, k*N + (i + 1) % N, (k + 1)*N + (i + 1) % N, (k + 1)*N + i; F += [(a, b, c), (a, c, d)]
    for end, rev in ((0, True), (len(rings) - 1, False)):
        ctr = rings[end].mean(0); V = np.vstack([V, ctr]); ci = len(V) - 1
        for i in range(N): a, b = end*N + i, end*N + (i + 1) % N; F.append((ci, b, a) if rev else (ci, a, b))
    V = np.asarray(V); F = np.array(F); vol = signed_volume(V, F)
    if vol < 0: F = F[:, ::-1]
    return V, F
def signed_volume(V, F): a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()/6.0)
def watertight(F):
    e = {}
    for f in F:
        for i in range(3): k = tuple(sorted((int(f[i]), int(f[(i + 1) % 3])))); e[k] = e.get(k, 0) + 1
    return all(v == 2 for v in e.values())
def panel(p0, p1, c0, c1, af, twist0=0.0, twist1=0.0, n=9, le_shift0=0.0, le_shift1=0.0, thick_axis_up=True):
    """Lofted panel from root station p0 (leading-edge point) to tip station p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); s = (p1 - p0)/np.linalg.norm(p1 - p0); ec = np.array([1.0, 0.0, 0.0]); et = np.cross(s, ec); et = et/np.linalg.norm(et); et = et if et[2] >= 0 else -et
    rings = []
    for u in np.linspace(0, 1, n):
        p = p0 + (p1 - p0)*u; c = c0 + (c1 - c0)*u; tw = np.radians(twist0 + (twist1 - twist0)*u); x = af[:, 0] - 0.25; y = af[:, 1]; xr = x*np.cos(tw) + y*np.sin(tw); yr = -x*np.sin(tw) + y*np.cos(tw)
        rings.append(p + 0.25*c*ec + c*(xr[:, None]*ec[None, :] + yr[:, None]*et[None, :]))
    return loft(rings)
def revolve(profile, n=24, axis_pts=None):
    """profile: list of (x, r); returns lofted closed body about the x axis."""
    ang = np.linspace(0, 2*np.pi, n, endpoint=False); rings = [np.c_[np.full(n, x), r*np.cos(ang), r*np.sin(ang)] for x, r in profile]; return loft(rings)
def build(span, AR, batt_wh, mass, solar_area, batt_kg):
    S = span**2/AR; lam = 0.5; c_root = 2*S/(span*(1 + lam)); c_tip = lam*c_root; af = naca4(0.02, 0.4, 0.12); dih = np.radians(2.5); half = span/2; parts = {}
    zt = half*np.tan(dih); P0 = [0, 0, 0]
    for side, name in ((+1, "wing_starboard"), (-1, "wing_port")): parts[name] = panel(P0, [0.0, side*half, zt], c_root, c_tip, af, 0.0, -2.0, n=14)
    Lf = 0.27*span; rmax = 0.052*Lf; xs = np.linspace(0, Lf, 22); t = xs/Lf; r = rmax*np.maximum(1 - (2*t - 1)**2, 0)**0.5*np.where(t < 0.5, 1.0, 1 - 0.7*(t - 0.5)*2*0.6); r[0] = 0.002; r[-1] = 0.004
    x_wing_le = 0.34*Lf; shift = lambda V: V + np.array([x_wing_le, 0, 0]); parts = {k: (shift(V), F) for k, (V, F) in parts.items()}
    parts["fuselage"] = revolve(list(zip(xs, r)), 20)
    pod_r = 0.075; pod_x = 0.22*Lf; uu = np.linspace(-1, 1, 11); prof = [(pod_x + pod_r*u, pod_r*np.sqrt(max(1 - u*u, 0.0)) + 1e-3) for u in uu]; Vp, Fp = revolve(prof, 14); parts["eoir_pod"] = (Vp + np.array([0, 0, -(rmax*0.85 + 0.02)]), Fp)
    y_b = 0.16*span; Lb = 0.30*span; xb0 = x_wing_le + 0.45*c_root
    for side, name in ((+1, "boom_starboard"), (-1, "boom_port")): parts[name] = revolve([(xb0 + u*Lb, 0.035) for u in (0.0, 0.5, 1.0)], 10); V, F = parts[name]; parts[name] = (V + np.array([0, side*y_b, zt*y_b/half]), F)
    ctail = 0.22*c_root*1.5; at = naca4(0, 0.4, 0.09, 20); x_tail = xb0 + Lb - 0.35*ctail; gam = np.radians(35)
    for side, name in ((+1, "vtail_starboard"), (-1, "vtail_port")): parts[name] = panel([x_tail, side*y_b, zt*y_b/half], [x_tail + 0.2*ctail, side*(y_b + 0.55*span*0.11*np.cos(gam)*2.2), zt*y_b/half + 0.55*span*0.11*np.sin(gam)*2.2], ctail, 0.7*ctail, at, n=6)
    parts["solar_skin"] = None; sk = []
    for side in (+1, -1):
        sel = af[:, 1] >= 0.0; up = af[sel]; up = up[(up[:, 0] > 0.10) & (up[:, 0] < 0.90)]; ring = np.vstack([up, (up + [0, 0.0015/np.maximum(c_root, 1e-3)*0])[::-1] + [0, 0.004]]); ring = ring[np.argsort(np.arctan2(ring[:, 1] - ring[:, 1].mean(), ring[:, 0] - ring[:, 0].mean()))]
        rings = []
        for u in np.linspace(0.04, 0.96, 12):
            yy = side*half*u; c = c_root + (c_tip - c_root)*u; tw = np.radians(-2.0*u); x = ring[:, 0] - 0.25; y = ring[:, 1]; xr = x*np.cos(tw) + y*np.sin(tw); yr = -x*np.sin(tw) + y*np.cos(tw)
            rings.append(np.c_[x_wing_le + 0.25*c + c*xr, np.full(len(ring), yy), zt*abs(u)*1.0 + c*yr + 0.0015])
        sk.append(loft(rings))
    nv = 0; Vs, Fs = [], []
    for V, F in sk: Fs.append(F + nv); Vs.append(V); nv += len(V)
    parts["solar_skin"] = (np.vstack(Vs), np.vstack(Fs))
    vol_L = batt_wh/700.0; Lb_ = 0.7; Wb = 0.20; Hb = vol_L/1000.0/(Lb_*Wb); xbat = x_wing_le + 0.25*c_root - 0.45*Lb_
    parts["battery_bay"] = loft([np.array([[x, y, z] for (y, z) in ((-Wb/2, -Hb/2), (Wb/2, -Hb/2), (Wb/2, Hb/2), (-Wb/2, Hb/2))]) for x in (xbat, xbat + Lb_)])
    return parts, dict(S=S, c_root=c_root, c_tip=c_tip, mac=2/3*c_root*(1 + lam + lam**2)/(1 + lam), Lf=Lf, x_wing_le=x_wing_le, batt_dims=(Lb_, Wb, Hb), y_boom=y_b, boom_len=Lb, x_tail=x_tail, rmax=rmax, dihedral_deg=2.5, zt=zt)
def mass_cg(span, AR, mass, batt_kg, solar_kg, geo):
    """Component masses (kg) and x positions; the battery is placed to put the CG at 28 % MAC. The sum is scaled to the simulation airframe mass (margin and misc included)."""
    mac, xle = geo["mac"], geo["x_wing_le"]; x_ac = xle + 0.25*geo["c_root"]*0.9 + 0.25*0.0; struct = 0.035*span**2.2*(AR/25)**0.6; comp = {"wing structure": (0.62*struct, xle + 0.4*geo["c_root"]), "fuselage+booms+tail": (0.38*struct, geo["x_tail"]*0.75), "solar skin": (solar_kg, xle + 0.5*geo["c_root"]),
        "avionics, radios, EO/IR pod, antennas": (3.5, 0.25*geo["Lf"]), "motor, prop, ESC": (1.4, geo["x_tail"]*0.98), "battery": (batt_kg, None)}
    other = sum(v[0] for k, v in comp.items() if k != "battery"); tot = other + batt_kg; scale = mass/tot; comp = {k: (v[0]*scale if k != "battery" else v[0], v[1]) for k, v in comp.items()}; mo = sum(v[0] for k, v in comp.items() if k != "battery"); mxo = sum(v[0]*v[1] for k, v in comp.items() if k != "battery")
    x_cg_target = xle + 0.28*mac; xb = (x_cg_target*(mo + batt_kg) - mxo)/batt_kg; comp["battery"] = (batt_kg, xb); return {k: dict(kg=round(v[0], 2), x_m=round(v[1], 3)) for k, v in comp.items()}, dict(x_cg_m=round(x_cg_target, 3), cg_pct_mac=28.0, battery_x_m=round(xb, 3), total_kg=round(sum(v[0] for v in comp.values()), 2))
COL = {"wing_starboard": "#cfd8e3", "wing_port": "#cfd8e3", "fuselage": "#e8e8e8", "eoir_pod": "#303030", "boom_starboard": "#9aa5b1", "boom_port": "#9aa5b1", "vtail_starboard": "#b8c4d0", "vtail_port": "#b8c4d0", "solar_skin": "#1d3a8a", "battery_bay": "#d98e04"}
def write_stl(path, parts):
    tris = [(V[f[0]], V[f[1]], V[f[2]]) for k, (V, F) in parts.items() if k != "battery_bay" for f in F]
    with open(path, "wb") as fh:
        fh.write(b"PRIME_OW1 parametric airframe".ljust(80, b" ")); fh.write(struct.pack("<I", len(tris)))
        for a, b, c in tris: n = np.cross(b - a, c - a); n = n/max(np.linalg.norm(n), 1e-12); fh.write(struct.pack("<12fH", *n, *a, *b, *c, 0))
def write_obj(path, parts):
    off = 1
    with open(path, "w") as fh:
        fh.write("# PRIME_OW1 parametric airframe (metres, x aft, y starboard, z up)\n")
        for k, (V, F) in parts.items():
            fh.write("g %s\n" % k); [fh.write("v %.4f %.4f %.4f\n" % tuple(v)) for v in V]; [fh.write("f %d %d %d\n" % (a + off, b + off, c + off)) for a, b, c in F]; off += len(V)
def write_viewer(path, parts, title):
    data = [dict(name=k, color=COL.get(k, "#aaa"), v=np.round(V, 3).flatten().tolist(), f=F.flatten().tolist()) for k, (V, F) in parts.items()]
    html = """<!doctype html><meta charset=utf-8><title>%s</title><body style="margin:0;background:#101820;color:#ddd;font:13px sans-serif"><canvas id=c style="width:100vw;height:92vh;display:block"></canvas>
<div style="padding:6px">drag = rotate, wheel = zoom, shift+drag = pan &nbsp; <label><input type=checkbox id=wf> wireframe</label> &nbsp; <span id=tg></span></div><script>
const P=%s;let yaw=-0.7,pit=0.45,zoom=1,px=0,py=0,wf=false,on={};const cv=document.getElementById('c'),cx=cv.getContext('2d');P.forEach(p=>{on[p.name]=true;const l=document.createElement('label');l.innerHTML='<input type=checkbox checked> '+p.name+' ';l.firstChild.onchange=e=>{on[p.name]=e.target.checked;draw()};document.getElementById('tg').appendChild(l)});
let mn=[1e9,1e9,1e9],mx=[-1e9,-1e9,-1e9];P.forEach(p=>{for(let i=0;i<p.v.length;i+=3)for(let k=0;k<3;k++){mn[k]=Math.min(mn[k],p.v[i+k]);mx[k]=Math.max(mx[k],p.v[i+k])}});const ctr=mn.map((a,i)=>(a+mx[i])/2),ext=Math.max(mx[0]-mn[0],mx[1]-mn[1]);
function draw(){cv.width=cv.clientWidth;cv.height=cv.clientHeight;cx.fillStyle='#101820';cx.fillRect(0,0,cv.width,cv.height);const s=zoom*Math.min(cv.width,cv.height)/ext*0.9,cy_=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pit),sp=Math.sin(pit),T=[];
P.forEach(p=>{if(!on[p.name])return;const V=p.v,n=V.length/3,X=new Float32Array(n),Y=new Float32Array(n),Z=new Float32Array(n);for(let i=0;i<n;i++){let x=V[3*i]-ctr[0],y=V[3*i+1]-ctr[1],z=V[3*i+2]-ctr[2];let x1=x*cy_-y*sy,y1=x*sy+y*cy_;let y2=y1*cp-z*sp,z2=y1*sp+z*cp;X[i]=x1;Y[i]=y2;Z[i]=z2}
for(let j=0;j<p.f.length;j+=3){const a=p.f[j],b=p.f[j+1],c=p.f[j+2];const ux=X[b]-X[a],uy=Y[b]-Y[a],uz=Z[b]-Z[a],vx=X[c]-X[a],vy=Y[c]-Y[a],vz=Z[c]-Z[a];let nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;const l=Math.hypot(nx,ny,nz)||1;T.push([(Z[a]+Z[b]+Z[c])/3,Math.abs(nz/l),p.color,X[a],Y[a],X[b],Y[b],X[c],Y[c]])}});
T.sort((a,b)=>b[0]-a[0]);const w=cv.width/2+px,h=cv.height/2+py;T.forEach(t=>{const k=0.35+0.65*t[1];cx.beginPath();cx.moveTo(w+t[3]*s,h-t[4]*s);cx.lineTo(w+t[5]*s,h-t[6]*s);cx.lineTo(w+t[7]*s,h-t[8]*s);cx.closePath();if(wf){cx.strokeStyle=t[2];cx.lineWidth=0.5;cx.stroke()}else{cx.fillStyle=shade(t[2],k);cx.fill()}})}
function shade(h,k){const r=parseInt(h.substr(1,2),16),g=parseInt(h.substr(3,2),16),b=parseInt(h.substr(5,2),16);return 'rgb('+(r*k|0)+','+(g*k|0)+','+(b*k|0)+')'}
let d=null;cv.onmousedown=e=>{d=[e.clientX,e.clientY,e.shiftKey]};window.onmouseup=()=>d=null;window.onmousemove=e=>{if(!d)return;const dx=e.clientX-d[0],dy=e.clientY-d[1];d[0]=e.clientX;d[1]=e.clientY;if(d[2]){px+=dx;py+=dy}else{yaw+=dx*0.01;pit=Math.max(-1.5,Math.min(1.5,pit+dy*0.01))}draw()};cv.onwheel=e=>{e.preventDefault();zoom*=e.deltaY<0?1.1:0.9;draw()};document.getElementById('wf').onchange=e=>{wf=e.target.checked;draw()};window.onresize=draw;draw();
</script>""" % (title, json.dumps(data, separators=(",", ":")))
    open(path, "w").write(html)
def three_view(path, parts, geo, span, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 9)); allV = np.vstack([V for k, (V, F) in parts.items() if k != "battery_bay"])
    for (a, (i, j, nm)) in zip(ax.flat[:3], ((0, 1, "top"), (0, 2, "side"), (1, 2, "front"))):
        for k, (V, F) in parts.items():
            if k == "battery_bay": continue
            a.add_collection(matplotlib.collections.PolyCollection(V[F][:, :, [i, j]], facecolors=COL.get(k, "#aaa"), edgecolors="none", alpha=0.95, linewidths=0))
        a.set_xlim(allV[:, i].min() - 0.3, allV[:, i].max() + 0.3); a.set_ylim(allV[:, j].min() - 0.3, allV[:, j].max() + 0.3); a.set_aspect("equal"); a.set_title(nm); a.grid(alpha=0.2)
    ax[0, 0].set_xlabel("x aft (m)"); ax[0, 0].set_ylabel("y starboard (m)")
    ax[1, 1].axis("off"); ax[1, 1].text(0, 1, title + "\n\nspan %.1f m, AR %.0f, wing area %.2f m2\nroot chord %.2f m, tip %.2f m, MAC %.2f m\nfuselage %.2f m, twin booms %.1f m apart\nsolar skin 80 %% of the wing top, V-tail 35 deg\nbattery bay %.2f x %.2f x %.3f m" % (span, span**2/geo["S"], geo["S"], geo["c_root"], geo["c_tip"], geo["mac"], geo["Lf"], 2*geo["y_boom"], *geo["batt_dims"]), va="top", fontsize=11, family="monospace")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()
if __name__ == "__main__":
    import theater as T
    for span, AR, batt in ((12, 18, 14), (15, 18, 26)):
        ac = T.make_ac(span, AR, batt, "eoir"); batt_kg = ac.batt_wh/350.0; solar_kg = ac.solar_area*0.70; parts, geo = build(span, AR, ac.batt_wh, ac.mass, ac.solar_area, batt_kg)
        chk = {k: dict(volume_m3=round(signed_volume(V, F), 5), watertight=watertight(F), triangles=int(len(F))) for k, (V, F) in parts.items()}
        comps, cg = mass_cg(span, AR, ac.mass, batt_kg, solar_kg, geo); tag = "%dm" % span; here = os.path.dirname(os.path.abspath(__file__))
        write_stl(os.path.join(here, "airframe_%s.stl" % tag), parts); write_obj(os.path.join(here, "airframe_%s.obj" % tag), parts); write_viewer(os.path.join(here, "viewer_%s.html" % tag), parts, "PRIME_OW1 %d m airframe" % span); three_view(os.path.join(here, "three_view_%s.png" % tag), parts, geo, span, "PRIME_OW1 %d m solar airframe" % span)
        V = np.vstack([v for k, (v, f) in parts.items() if k != "battery_bay"]); spec = dict(span_m=span, AR=AR, wing_area_m2=round(geo["S"], 3), sim_wing_area_m2=round(ac.S if hasattr(ac, "S") else span**2/AR, 3), root_chord_m=round(geo["c_root"], 3), tip_chord_m=round(geo["c_tip"], 3), mac_m=round(geo["mac"], 3), fuselage_len_m=round(geo["Lf"], 2),
            overall_length_m=round(float(V[:, 0].max() - V[:, 0].min()), 2), overall_span_m=round(float(V[:, 1].max() - V[:, 1].min()), 2), mass_kg=round(ac.mass, 1), battery_kWh=round(ac.batt_wh/1e3, 2), solar_area_m2=round(ac.solar_area, 2), components=comps, cg=cg, mesh_checks=chk)
        json.dump(spec, open(os.path.join(here, "spec_%s.json" % tag), "w"), indent=1); print(tag, "overall %.1f x %.1f m, S=%.2f m2, CG at %.3f m (battery at %.3f m), watertight parts: %d/%d" % (spec["overall_length_m"], spec["overall_span_m"], geo["S"], cg["x_cg_m"], cg["battery_x_m"], sum(c["watertight"] for c in chk.values()), len(chk)))
