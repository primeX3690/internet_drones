"""Aircraft + environment models for the persistent ocean-wind drone."""
from dataclasses import dataclass
import numpy as np

G = 9.81
RHO = 1.225

@dataclass
class Aircraft:
    name: str = "A30"
    mass: float = 30.0        # kg takeoff
    span: float = 6.0         # m
    AR: float = 20.0
    CD0: float = 0.016        # incl. booms, tail, retracted turbine pods
    e: float = 0.9
    CLmax: float = 1.2
    eta_prop: float = 0.62    # battery->air power (motor*ESC*prop)
    solar_eff: float = 0.22   # flexible cells, module level
    solar_cover: float = 0.75 # fraction of wing area covered
    batt_kg: float = 8.0
    batt_wh_kg: float = 300.0 # pack level
    hotel_w: float = 60.0     # avionics + mesh radio + payload
    @property
    def S(self): return self.span**2 / self.AR
    @property
    def k(self): return 1.0 / (np.pi * self.e * self.AR)
    @property
    def batt_wh(self): return self.batt_kg * self.batt_wh_kg
    @property
    def solar_area(self): return self.S * self.solar_cover
    def p_level(self, V=None):
        """Electrical power for steady level flight (W). If V None -> min-power speed."""
        W = self.mass * G
        if V is None:
            Vs = np.linspace(7, 40, 500)
            return float(np.min(self.p_level(Vs))), float(Vs[np.argmin(self.p_level(Vs))])
        V = np.asarray(V, float)
        CL = W / (0.5 * RHO * V**2 * self.S)
        CD = self.CD0 + self.k * CL**2
        D = 0.5 * RHO * V**2 * self.S * CD
        P = D * V / self.eta_prop
        return np.where(CL <= self.CLmax, P, np.inf)

def wind_profile(h, Wref, z0=2e-4, href=10.0):
    """Neutral log-law marine boundary layer, Wref = wind at 10 m."""
    return Wref * np.log((h + z0) / z0) / np.log((href + z0) / z0)

def solar_clear_w_m2(lat_deg, doy, hour_utc_local):
    """Clear-sky irradiance on horizontal surface (Meinel model), W/m^2."""
    lat = np.radians(lat_deg)
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365.0)
    ha = np.radians(15.0 * (hour_utc_local - 12.0))
    cosz = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    cosz = np.clip(cosz, 0, 1)
    am = np.where(cosz > 0.02, 1.0 / np.maximum(cosz, 1e-3), 40.0)
    I = 1361.0 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365.0)) * 0.7**(am**0.678) * cosz
    return np.where(cosz > 0.02, I, 0.0)
