"""Component drag build-up and spar-weight check (replaces assumed CD0 = 0.013 and struct_k with calculated numbers). Hand-calculation grade, NOT CFD/wind tunnel.
Flat-plate friction with transition (Schlichting/Prandtl-Schlichting), form factors (Hoerner), induced drag from lifting-line e, spar from bending theory."""
import numpy as np
from aircraft import RHO, G
MU = 1.78e-5
def cf(Re, xtr=0.3):
    """Mixed laminar/turbulent flat-plate friction coefficient with transition at fraction xtr of chord."""
    turb = 0.455/np.log10(Re)**2.58
    if xtr <= 0: return turb
    Retr = xtr*Re; cf_t_full = turb; cf_t_lead = 0.455/np.log10(Retr)**2.58 if Retr > 1e4 else turb
    return xtr*0 + (cf_t_full - xtr*cf_t_lead + xtr*(1.328/np.sqrt(Retr)))                                    # Prandtl-Schlichting interpolation (laminar front part)
def cd0_buildup(span, AR, V=8.5, tc=0.12, fus_len=3.2, fus_d=0.28, rough=1.10):
    S = span**2/AR; c = S/span; Re_w = RHO*V*c/MU
    FF_w = 1 + 2.0*tc + 60*tc**4; Swet_w = 2.04*S; cd_w = cf(Re_w, 0.35)*FF_w*Swet_w/S
    Re_f = RHO*V*fus_len/MU; FF_f = 1 + 60/(fus_len/fus_d)**3 + (fus_len/fus_d)/400; Swet_f = np.pi*fus_d*fus_len*0.75; cd_f = cf(Re_f, 0.0)*FF_f*Swet_f/S
    S_h = 0.12*S; c_h = np.sqrt(S_h/4.0); Re_h = RHO*V*c_h/MU; cd_t = (cf(Re_h, 0.3)*(1 + 2*0.09 + 60*0.09**4)*2.04*S_h)/S + (cf(Re_h, 0.3)*1.3*2.04*0.04*S)/S
    cd_int = 0.08*cd_w + 0.0004; cd_antenna_payload = 0.0006 + 0.0003      # 8-sector antenna fairings, gimbal/radome, pitot, camera ports (ASSUMED frontal-area estimate)
    tot = (cd_w + cd_f + cd_t + cd_int + cd_antenna_payload)*rough
    return dict(Re_wing=Re_w, wing=cd_w, fuselage=cd_f, tail=cd_t, interference=cd_int, payload_antennas=cd_antenna_payload, total_CD0=tot)
def spar_mass(span, mass, n_limit=4.0, n_ult=1.5, tc=0.12, AR=18, E=115e9, sigma_allow=600e6, rho=1550.0, defl_max_frac=0.15):
    """Cantilever half-wing with unidirectional carbon caps; the cap area is the larger of (a) ultimate bending strength and (b) 1 g tip deflection <= 15% of the
    semi-span (at these loads strength (4 g limit, 1.5 safety) governs over 1 g tip deflection). Taper factor 0.5 on mass. Skin/ribs/fuselage/tail/joints are NOT included."""
    S = span**2/AR; c = S/span; h = 0.75*tc*c; L = span/2
    M_root = n_limit*n_ult*mass*G/2*(4*L/(3*np.pi)); A_str = M_root/(sigma_allow*h)
    F = mass*G/2; I_req = F*L**3/(8*E*defl_max_frac*L); A_stf = 2*I_req/h**2
    A = max(A_str, A_stf); m_caps = 2*rho*A*L*2*0.5
    return dict(M_root_Nm=M_root, A_strength_cm2=A_str*1e4, A_stiffness_cm2=A_stf*1e4, governing="stiffness" if A_stf > A_str else "strength", spar_caps_kg=m_caps)
if __name__ == "__main__":
    print("CD0 build-up (V=8.5 m/s, Re~3e5):")
    for sp in (12, 13, 14, 15): d = cd0_buildup(sp, 18); print(" span %2d m  " % sp, {k: round(float(v), 4) if k != "Re_wing" else int(v) for k, v in d.items()})
    from siteconf import airframe
    for sp, b in ((12, 14), (13, 18), (14, 22), (15, 26)):
        ac = airframe(sp, 18, b); m = spar_mass(sp, ac.mass); print(" span %2d m mass %.1f kg: cap area strength %.1f / stiffness %.1f cm2 -> %s governs, spar caps %.2f kg (whole structure in package model: %.2f kg)" % (sp, ac.mass, m["A_strength_cm2"], m["A_stiffness_cm2"], m["governing"], m["spar_caps_kg"], 0.035*sp**2.2*(18/25)**0.6))
