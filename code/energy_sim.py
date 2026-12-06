"""Hourly maritime energy balance with battery, thermal and salt-fog derating.

Environmental and pack parameters are explicit engineering assumptions until
replaced by the selected battery/motor/propeller qualification data.
"""

from dataclasses import dataclass
from math import gamma
import json
import pickle
from pathlib import Path

import numpy as np
from aircraft import *


REGIONS = {
    "Trade winds 12N": (12, 7.0, 2.4),
    "North Atlantic 45N": (45, 9.5, 2.1),
    "Southern Ocean 50S": (-50, 11.0, 2.0),
}


@dataclass(frozen=True)
class BatteryConfig:
    """Pack-level equivalent-circuit and thermal assumptions."""

    nominal_voltage_v: float = 22.2
    internal_resistance_ohm: float = 0.045
    max_discharge_c: float = 2.0
    max_charge_c: float = 0.5
    discharge_efficiency: float = 0.97
    charge_efficiency: float = 0.95
    min_operating_temp_c: float = -20.0
    max_operating_temp_c: float = 55.0
    charge_min_temp_c: float = 0.0
    charge_max_temp_c: float = 45.0
    thermal_capacity_j_k: float = 18000.0
    thermal_conductance_w_k: float = 2.0

    def __post_init__(self):
        positive = (
            self.nominal_voltage_v, self.internal_resistance_ohm,
            self.max_discharge_c, self.max_charge_c,
            self.thermal_capacity_j_k, self.thermal_conductance_w_k,
        )
        if not all(np.isfinite(v) and v > 0.0 for v in positive):
            raise ValueError("battery electrical and thermal parameters must be positive")
        if not 0.0 < self.discharge_efficiency <= 1.0 or not 0.0 < self.charge_efficiency <= 1.0:
            raise ValueError("battery efficiencies must be in (0, 1]")
        if not self.min_operating_temp_c < self.max_operating_temp_c:
            raise ValueError("battery operating temperature range is invalid")
        if not self.charge_min_temp_c < self.charge_max_temp_c:
            raise ValueError("battery charge temperature range is invalid")


@dataclass(frozen=True)
class MaritimeDerating:
    """Lumped salt deposition and motor thermal model."""

    salt_fog_rate_per_hour: float = 2.0e-5
    salt_wash_rate_per_hour: float = 0.02
    max_propulsion_efficiency_loss: float = 0.15
    motor_thermal_capacity_j_k: float = 12000.0
    motor_thermal_conductance_w_k: float = 3.0
    motor_soft_limit_c: float = 75.0
    motor_hard_limit_c: float = 105.0
    minimum_motor_efficiency_factor: float = 0.55
    minimum_motor_power_factor: float = 0.25

    def __post_init__(self):
        if not np.all(np.isfinite((
            self.salt_fog_rate_per_hour, self.salt_wash_rate_per_hour,
            self.max_propulsion_efficiency_loss, self.motor_thermal_capacity_j_k,
            self.motor_thermal_conductance_w_k, self.motor_soft_limit_c,
            self.motor_hard_limit_c, self.minimum_motor_efficiency_factor,
            self.minimum_motor_power_factor,
        ))):
            raise ValueError("maritime derating parameters must be finite")
        if self.salt_fog_rate_per_hour < 0 or self.salt_wash_rate_per_hour < 0:
            raise ValueError("salt deposition and wash rates cannot be negative")
        if not 0.0 <= self.max_propulsion_efficiency_loss < 1.0:
            raise ValueError("max salt-fog efficiency loss must be in [0, 1)")
        if self.motor_thermal_capacity_j_k <= 0 or self.motor_thermal_conductance_w_k <= 0:
            raise ValueError("motor thermal parameters must be positive")
        if not self.motor_soft_limit_c < self.motor_hard_limit_c:
            raise ValueError("motor thermal limits must be ordered")
        if not 0.0 < self.minimum_motor_efficiency_factor <= 1.0:
            raise ValueError("minimum motor efficiency factor must be in (0, 1]")
        if not 0.0 < self.minimum_motor_power_factor <= 1.0:
            raise ValueError("minimum motor power factor must be in (0, 1]")


def load_soar_curve(name):
    """Load a legacy CasADi soaring result pickle and return wind/power arrays."""
    path = Path("soar_{}_0.pkl".format(name))
    with path.open("rb") as source:
        result = pickle.load(source)
    wind = np.array(sorted(result), dtype=float)
    power = np.array([
        max(result[w]["Pmean_W"], 0.0) if result[w]["ok"] else np.nan for w in wind
    ], dtype=float)
    valid = np.isfinite(wind) & (wind >= 0.0)
    if not np.any(valid):
        raise ValueError("soaring curve contains no valid wind samples")
    return wind[valid], power[valid]


def gen_wind(rng, hours, mean, k, tau_h=30.0):
    if hours <= 0 or mean <= 0 or k <= 0 or tau_h <= 0:
        raise ValueError("hours, mean wind, Weibull shape and correlation time must be positive")
    a = np.exp(-1.0 / tau_h)
    z = np.zeros(hours)
    z[0] = rng.normal()
    for i in range(1, hours):
        z[i] = a * z[i - 1] + np.sqrt(1.0 - a * a) * rng.normal()
    from scipy.stats import norm
    u = norm.cdf(z)
    scale = mean / gamma(1.0 + 1.0 / k)
    wind = scale * (-np.log(1.0 - np.clip(u, 0.0, 0.999999))) ** (1.0 / k)
    t = np.arange(hours)
    return wind * (1.0 + 0.15 * np.cos(2.0 * np.pi * t / 8760.0))


def gen_cloud(rng, hours, tau_h=20.0):
    if hours <= 0 or tau_h <= 0:
        raise ValueError("hours and cloud correlation time must be positive")
    a = np.exp(-1.0 / tau_h)
    z = np.zeros(hours)
    z[0] = rng.normal()
    for i in range(1, hours):
        z[i] = a * z[i - 1] + np.sqrt(1.0 - a * a) * rng.normal()
    return np.clip(0.62 + 0.25 * z, 0.08, 1.0)


def _ocv_voltage(soc, nominal_voltage):
    points = np.array([0.0, 0.05, 0.10, 0.20, 0.50, 0.80, 0.95, 1.0])
    ratios = np.array([0.82, 0.88, 0.91, 0.94, 0.98, 1.01, 1.03, 1.04])
    return float(nominal_voltage * np.interp(np.clip(soc, 0.0, 1.0), points, ratios))


def _thermal_factor(temp_c, soft_c, hard_c, minimum_factor):
    if temp_c <= soft_c:
        return 1.0
    if temp_c >= hard_c:
        return minimum_factor
    fraction = (temp_c - soft_c) / (hard_c - soft_c)
    return float(1.0 - fraction * (1.0 - minimum_factor))


def _advance_temperature(temp_c, ambient_c, heat_w, conductance_w_k, capacity_j_k, dt_s):
    decay = np.exp(-conductance_w_k * dt_s / capacity_j_k)
    return float(
        ambient_c + (temp_c - ambient_c) * decay
        + heat_w / conductance_w_k * (1.0 - decay)
    )


def _battery_step(
    energy_wh, capacity_wh, requested_w, solar_surplus_w, dt_h,
    temp_c, ambient_c, config, minimum_energy_wh=0.0,
):
    soc = float(np.clip(energy_wh / capacity_wh, 0.0, 1.0))
    voc = _ocv_voltage(soc, config.nominal_voltage_v)
    thermal_limit = _thermal_factor(
        temp_c, config.max_operating_temp_c - 12.0,
        config.max_operating_temp_c, 0.0,
    )
    cold_limit = (
        0.0 if temp_c <= config.min_operating_temp_c
        else float(np.clip((temp_c - config.min_operating_temp_c) / 15.0, 0.0, 1.0))
    )
    max_power = min(
        capacity_wh * config.max_discharge_c * thermal_limit * cold_limit,
        voc * voc / (4.0 * config.internal_resistance_ohm) * 0.9,
    )
    energy_power_limit = (
        max(energy_wh - minimum_energy_wh, 0.0)
        * config.discharge_efficiency / dt_h
    )
    served_w = min(requested_w, max_power, energy_power_limit)
    discriminant = max(voc * voc - 4.0 * config.internal_resistance_ohm * served_w, 0.0)
    current_a = (
        2.0 * served_w / (voc + np.sqrt(discriminant))
        if served_w > 0.0 else 0.0
    )
    terminal_v = voc - current_a * config.internal_resistance_ohm
    battery_heat_w = current_a ** 2 * config.internal_resistance_ohm
    available_wh = max(energy_wh - minimum_energy_wh, 0.0)
    discharge_wh = min(
        available_wh,
        served_w * dt_h / config.discharge_efficiency,
    )
    stored_energy_wh = energy_wh - discharge_wh
    unmet_w = max(requested_w - served_w, 0.0)
    if requested_w <= solar_surplus_w:
        charge_request = max(solar_surplus_w - requested_w, 0.0)
        charge_allowed = (
            config.charge_min_temp_c <= temp_c <= config.charge_max_temp_c
        )
        max_charge_w = capacity_wh * config.max_charge_c if charge_allowed else 0.0
        charge_w = min(charge_request, max_charge_w)
        stored_energy_wh = min(
            capacity_wh,
            stored_energy_wh + charge_w * dt_h * config.charge_efficiency,
        )
        current_a = -charge_w / max(voc, 1e-6)
        terminal_v = voc - current_a * config.internal_resistance_ohm
        battery_heat_w = current_a ** 2 * config.internal_resistance_ohm
    else:
        charge_w = 0.0
    next_temp = _advance_temperature(
        temp_c, ambient_c, battery_heat_w, config.thermal_conductance_w_k,
        config.thermal_capacity_j_k, dt_h * 3600.0,
    )
    return (
        float(np.clip(stored_energy_wh, 0.0, capacity_wh)),
        next_temp,
        float(terminal_v),
        float(current_a),
        float(unmet_w),
        float(charge_w),
    )


def simulate_year(
    ac,
    lat,
    mean_w,
    k,
    soar=True,
    soar_curve=None,
    rng=None,
    soc0=0.8,
    floor=0.15,
    battery_config=None,
    maritime_derating=None,
    ambient_temp_c=27.0,
    salt_fog_exposure=1.0,
    rain_wash=0.0,
):
    """Simulate 8760 hourly steps, preserving the legacy output fields.

    `salt_fog_exposure` and `rain_wash` may be scalars or 8760-element arrays
    normalized to [0, 1]. They are exposure indices, not calibrated corrosion
    rates; tune `MaritimeDerating` from propulsion qualification tests.
    """
    if not 0.0 <= soc0 <= 1.0 or not 0.0 <= floor < soc0:
        raise ValueError("soc0 and reserve floor must satisfy 0 <= floor < soc0 <= 1")
    if not np.isfinite(lat) or not -90.0 <= lat <= 90.0:
        raise ValueError("latitude must be between -90 and 90 degrees")
    battery_config = battery_config or BatteryConfig()
    maritime_derating = maritime_derating or MaritimeDerating()
    rng = rng if rng is not None else np.random.default_rng()
    hours = 8760
    wind = gen_wind(rng, hours, mean_w, k)
    cloud = gen_cloud(rng, hours)
    ambient = np.broadcast_to(np.asarray(ambient_temp_c, dtype=float), (hours,))
    exposure = np.broadcast_to(np.asarray(salt_fog_exposure, dtype=float), (hours,))
    wash = np.broadcast_to(np.asarray(rain_wash, dtype=float), (hours,))
    if not (np.all(np.isfinite(ambient)) and np.all(np.isfinite(exposure)) and np.all(np.isfinite(wash))):
        raise ValueError("environment arrays must be finite")
    if np.any((exposure < 0) | (exposure > 1) | (wash < 0) | (wash > 1)):
        raise ValueError("salt exposure and rain wash must be in [0, 1]")

    t = np.arange(hours)
    day = (t // 24) % 365 + 1
    hour = t % 24 + 0.5
    irradiance = solar_clear_w_m2(lat, day, hour) * cloud
    solar_power = irradiance * ac.solar_area * ac.solar_eff
    level_power, _ = ac.p_level()
    if soar and soar_curve is not None:
        wind_grid, power_grid = (np.asarray(soar_curve[0], float), np.asarray(soar_curve[1], float))
        if wind_grid.ndim != 1 or power_grid.shape != wind_grid.shape or len(wind_grid) == 0:
            raise ValueError("soar_curve must contain equal non-empty 1D wind and power arrays")
        valid = np.isfinite(wind_grid) & np.isfinite(power_grid) & (wind_grid >= 0.0) & (power_grid >= 0.0)
        if not np.any(valid):
            raise ValueError("soar_curve has no valid wind/power samples")
        order = np.argsort(wind_grid[valid])
        wg, pg = wind_grid[valid][order], power_grid[valid][order]
        unique = np.r_[True, np.diff(wg) > 0.0]
        wg, pg = wg[unique], pg[unique]
        propulsive_power = np.where(
            wind >= wg[0], np.interp(wind, wg, pg), level_power
        )
        propulsive_power = np.minimum(propulsive_power, level_power)
    else:
        propulsive_power = np.full(hours, level_power)
    storm = wind > 22.0
    propulsive_power = np.where(
        storm, np.maximum(propulsive_power, level_power * 1.6), propulsive_power
    )

    capacity_wh = float(ac.batt_wh)
    if not np.isfinite(capacity_wh) or capacity_wh <= 0.0:
        raise ValueError("aircraft battery capacity must be finite and positive")
    energy = soc0 * capacity_wh
    battery_temp = float(ambient[0])
    motor_temp = float(ambient[0])
    salt_index = 0.0
    soc = np.zeros(hours)
    outages = np.zeros(hours, dtype=bool)
    load_power = np.zeros(hours)
    battery_temp_trace = np.zeros(hours)
    motor_temp_trace = np.zeros(hours)
    terminal_voltage = np.zeros(hours)
    battery_current = np.zeros(hours)
    propulsion_efficiency = np.zeros(hours)
    salt_trace = np.zeros(hours)
    unserved_energy_wh = 0.0
    charged_energy_wh = 0.0
    for i in range(hours):
        salt_index = float(np.clip(
            salt_index + maritime_derating.salt_fog_rate_per_hour * exposure[i]
            - maritime_derating.salt_wash_rate_per_hour * wash[i],
            0.0, 1.0,
        ))
        salt_efficiency = max(
            1.0 - maritime_derating.max_propulsion_efficiency_loss * salt_index,
            1.0 - maritime_derating.max_propulsion_efficiency_loss,
        )
        motor_factor = _thermal_factor(
            motor_temp, maritime_derating.motor_soft_limit_c,
            maritime_derating.motor_hard_limit_c,
            maritime_derating.minimum_motor_efficiency_factor,
        )
        motor_power_factor = _thermal_factor(
            motor_temp, maritime_derating.motor_soft_limit_c,
            maritime_derating.motor_hard_limit_c,
            maritime_derating.minimum_motor_power_factor,
        )
        actual_efficiency = max(ac.eta_prop * salt_efficiency * motor_factor, 0.05)
        mechanical_power = propulsive_power[i] * ac.eta_prop
        delivered_mechanical_power = mechanical_power * motor_power_factor
        actual_propulsion_load = delivered_mechanical_power / actual_efficiency
        propulsion_shortfall_w = (
            mechanical_power - delivered_mechanical_power
        ) / max(actual_efficiency, 0.05)
        demand = actual_propulsion_load + ac.hotel_w
        load_power[i] = demand
        solar_surplus = max(solar_power[i] - demand, 0.0)
        deficit = max(demand - solar_power[i], 0.0)
        old_energy = energy
        (
            energy, battery_temp, terminal_voltage[i], battery_current[i],
            unmet_w, charged_w,
        ) = _battery_step(
            energy, capacity_wh, deficit, solar_surplus, 1.0,
            battery_temp, ambient[i], battery_config, floor * capacity_wh,
        )
        if energy <= floor * capacity_wh + 1e-9 and deficit > 0:
            energy = max(energy, floor * capacity_wh)
            outages[i] = True
        if (
            unmet_w > 1e-6 or propulsion_shortfall_w > 1e-6
            or (old_energy <= floor * capacity_wh and deficit > 1e-6)
        ):
            outages[i] = True
            unserved_energy_wh += unmet_w + propulsion_shortfall_w
        charged_energy_wh += charged_w
        motor_loss = max(
            actual_propulsion_load - delivered_mechanical_power, 0.0
        )
        motor_temp = _advance_temperature(
            motor_temp, ambient[i], motor_loss,
            maritime_derating.motor_thermal_conductance_w_k,
            maritime_derating.motor_thermal_capacity_j_k, 3600.0,
        )
        soc[i] = energy / capacity_wh
        battery_temp_trace[i] = battery_temp
        motor_temp_trace[i] = motor_temp
        propulsion_efficiency[i] = actual_efficiency
        salt_trace[i] = salt_index

    return dict(
        soc=soc,
        out=outages,
        p_sol=solar_power,
        p_load=load_power,
        w=wind,
        outage_h=int(outages.sum()),
        min_soc=float(soc.min()),
        solar_wh_day=float(solar_power.sum() / 365.0),
        load_wh_day=float(load_power.sum() / 365.0),
        battery_temp_c=battery_temp_trace,
        motor_temp_c=motor_temp_trace,
        battery_voltage_v=terminal_voltage,
        battery_current_a=battery_current,
        propulsion_efficiency=propulsion_efficiency,
        salt_fog_index=salt_trace,
        unserved_energy_wh=float(unserved_energy_wh),
        charged_energy_wh=float(charged_energy_wh),
    )


def monte_carlo(ac, lat, mean_w, k, soar, curve, n=20, seed=1, **simulation_options):
    if n < 1:
        raise ValueError("n must be a positive integer")
    rng = np.random.default_rng(seed)
    runs = [
        simulate_year(
            ac, lat, mean_w, k, soar, curve, rng,
            **simulation_options
        )
        for _ in range(n)
    ]
    outage = np.array([run["outage_h"] for run in runs])
    load_energy = np.asarray(
        [float(run["load_wh_day"]) for run in runs], dtype=float
    )
    return dict(
        p_full_year=float(np.mean(outage == 0)),
        outage_pct_mean=float(100.0 * outage.mean() / 8760.0),
        outage_pct_p90=float(100.0 * np.percentile(outage, 90) / 8760.0),
        solar_wh_day=runs[0]["solar_wh_day"],
        load_wh_day=float(np.mean(load_energy)),
        runs=runs,
    )


if __name__ == "__main__":
    fleet = {
        "A30 (30kg, 6m)": ("A30", Aircraft(name="A30")),
        "A30+ (12kg battery)": ("A30", Aircraft(name="A30", batt_kg=12)),
        "A50 (50kg, 8m)": (
            "A50", Aircraft(name="A50", mass=50, span=8, AR=22, batt_kg=12)
        ),
    }
    rows = []
    for label, (curve_name, aircraft) in fleet.items():
        curve = load_soar_curve(curve_name)
        for region, (latitude, mean_wind, shape) in REGIONS.items():
            for use_soaring in (False, True):
                result = monte_carlo(
                    aircraft, latitude, mean_wind, shape, use_soaring, curve
                )
                rows.append(dict(
                    fleet=label, region=region, soaring=use_soaring,
                    **{key: value for key, value in result.items() if key != "runs"},
                ))
                print(
                    "{} {} soar={} solar={:.0f} load={:.0f} Wh/d outage mean {:.1f}% "
                    "p90 {:.1f}% full-year-prob {:.2f}".format(
                        label, region, use_soaring, result["solar_wh_day"],
                        result["load_wh_day"], result["outage_pct_mean"],
                        result["outage_pct_p90"], result["p_full_year"],
                    ),
                    flush=True,
                )
    with open("energy_results.json", "w", encoding="utf-8") as output:
        json.dump(rows, output, indent=1)
