"""Thermal and soaring feasibility envelope for the 12 m Arabian Sea drone.

Updraft strength, circling sink, sunlight duration and thermal parameters are
scenario inputs, not measured site/airframe data. Results are screening estimates.
"""

import json

import numpy as np
import theater as T
from energy_sim import BatteryConfig, MaritimeDerating


def run_thermal_check(
    ambient_temp_c=30.0,
    solar_hours=10.0,
    pack_temp_start_c=30.0,
    motor_temp_start_c=30.0,
    updraft_scenarios=(0.5, 1.0, 1.5),
    duty_scenarios=(0.05, 0.15, 0.30),
    salt_fog_index=0.25,
):
    if not np.isfinite(ambient_temp_c) or not np.isfinite(solar_hours) or solar_hours <= 0.0:
        raise ValueError("ambient temperature must be finite and solar_hours positive")
    if not 0.0 <= salt_fog_index <= 1.0:
        raise ValueError("salt_fog_index must be in [0, 1]")
    aircraft = T.make_ac(12, 18, 14, "eoir")
    speed, power, _, _ = T.tables(aircraft, 300.0)[:4]
    minimum_index = int(np.argmin(power))
    minimum_power = float(power[minimum_index])
    minimum_speed = float(speed[minimum_index])
    mass = aircraft.mass
    weight_n = mass * 9.81
    gliding_sink = minimum_power * aircraft.eta_prop / weight_n
    derating = MaritimeDerating()
    battery = BatteryConfig()
    salt_efficiency_factor = max(
        1.0 - derating.max_propulsion_efficiency_loss * salt_fog_index,
        1.0 - derating.max_propulsion_efficiency_loss,
    )
    rows = []
    for updraft in updraft_scenarios:
        if not np.isfinite(updraft):
            raise ValueError("updraft scenarios must be finite")
        # A 30-degree bank raises load factor and induced sink by sqrt(1/cos(phi)).
        banked_sink = gliding_sink / np.sqrt(np.cos(np.radians(30.0)))
        net_climb = float(updraft - banked_sink)
        feasible = net_climb > 0.0
        for duty in duty_scenarios:
            if not np.isfinite(duty) or not 0.0 <= duty <= 1.0:
                raise ValueError("soaring duty must be in [0, 1]")
            useful_duty = float(duty if feasible else 0.0)
            saved_power = minimum_power * useful_duty
            saved_energy = saved_power * solar_hours

            # Screening thermal state at steady nominal level flight. Loss heat
            # feeds a first-order lumped motor thermal model over one exposure.
            clean_mechanical = minimum_power * aircraft.eta_prop
            salt_prop_power = clean_mechanical / max(
                aircraft.eta_prop * salt_efficiency_factor, 0.05
            )
            motor_loss_w = max(salt_prop_power - clean_mechanical, 0.0)
            motor_decay = np.exp(
                -derating.motor_thermal_conductance_w_k * solar_hours * 3600.0
                / derating.motor_thermal_capacity_j_k
            )
            motor_temp = (
                ambient_temp_c
                + (motor_temp_start_c - ambient_temp_c) * motor_decay
                + motor_loss_w / derating.motor_thermal_conductance_w_k * (1.0 - motor_decay)
            )

            # Hotel-load battery heating estimate at nominal voltage; this is a
            # conservative equivalent-resistance model, not a cell simulation.
            battery_current = (minimum_power + aircraft.hotel_w) / battery.nominal_voltage_v
            battery_heat = battery_current ** 2 * battery.internal_resistance_ohm
            battery_decay = np.exp(
                -battery.thermal_conductance_w_k * solar_hours * 3600.0
                / battery.thermal_capacity_j_k
            )
            pack_temp = (
                ambient_temp_c
                + (pack_temp_start_c - ambient_temp_c) * battery_decay
                + battery_heat / battery.thermal_conductance_w_k * (1.0 - battery_decay)
            )
            rows.append(dict(
                updraft_mps=float(updraft),
                banked_sink_mps=float(banked_sink),
                net_climb_mps=net_climb,
                soaring_feasible=feasible,
                soaring_time_share=float(duty),
                effective_soaring_time_share=useful_duty,
                avg_power_saved_W=float(saved_power),
                energy_saved_Wh_per_day=float(saved_energy),
                share_of_pack=float(saved_energy / aircraft.batt_wh),
                salt_fog_index=float(salt_fog_index),
                propulsion_efficiency_factor=float(salt_efficiency_factor),
                projected_motor_temp_c=float(motor_temp),
                projected_battery_temp_c=float(pack_temp),
                battery_charge_allowed=bool(
                    battery.charge_min_temp_c <= pack_temp <= battery.charge_max_temp_c
                ),
                motor_thermal_derating=bool(motor_temp > derating.motor_soft_limit_c),
            ))
    return dict(
        mass_kg=float(mass),
        min_power_W=minimum_power,
        min_power_speed_mps=minimum_speed,
        still_air_sink_at_Pmin_mps=float(gliding_sink),
        ambient_temp_c=float(ambient_temp_c),
        solar_hours=float(solar_hours),
        cases=rows,
        notes=(
            "Screening model only. Updraft, salt deposition, thermal masses, "
            "heat-transfer coefficients and battery equivalent-circuit values "
            "require site measurements and component qualification."
        ),
    )


if __name__ == "__main__":
    result = run_thermal_check()
    with open("../results/thermal_check.json", "w", encoding="utf-8") as output:
        json.dump(result, output, indent=1)
    print(json.dumps(result, indent=0)[:900])
