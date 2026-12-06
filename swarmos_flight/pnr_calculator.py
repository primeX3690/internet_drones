"""Wind-aware return-energy and point-of-no-return calculations."""

import math
from typing import Callable, Union

import numpy as np


def _position(name, value):
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or result.size not in (2, 3) or not np.all(np.isfinite(result)):
        raise ValueError("{} must be a finite 2D or 3D vector".format(name))
    return result


def _nonnegative(name, value):
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("{} must be finite and non-negative".format(name))
    return float(value)


def _wind_at(wind, wind_model, pos, time_s):
    if wind_model is not None:
        sample = wind_model(np.asarray(pos, dtype=float).copy(), float(time_s))
    elif callable(wind):
        sample = wind(np.asarray(pos, dtype=float).copy(), float(time_s))
    else:
        sample = wind
    result = np.asarray(sample, dtype=float)
    if result.shape != (2,) and result.shape != (3,):
        raise ValueError("wind sample must be a 2D or 3D vector")
    if not np.all(np.isfinite(result)):
        raise ValueError("wind sample must be finite")
    if len(pos) == 3 and result.size == 2:
        return np.array([result[0], result[1], 0.0])
    return result[:len(pos)]


def _power(power_w_at, v_air):
    power = float(power_w_at(v_air))
    if not math.isfinite(power) or power < 0.0:
        raise ValueError("power_w_at must return finite non-negative power")
    return power


def ground_speed_toward(pos, dock, wind, v_air, wind_model=None, time_s=0.0):
    """Return range and achievable ground speed along the dock bearing."""
    pos = _position("pos", pos)
    dock = _position("dock", dock)
    if dock.shape != pos.shape:
        raise ValueError("pos and dock dimensions must match")
    if not math.isfinite(v_air) or v_air <= 0.0:
        raise ValueError("v_air must be finite and positive")
    if not math.isfinite(time_s):
        raise ValueError("time_s must be finite")
    delta = dock - pos
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-9:
        return 0.0, float(v_air)
    direction = delta / distance
    wind_vector = _wind_at(wind, wind_model, pos, time_s)
    return distance, float(v_air + np.dot(wind_vector, direction))


def return_energy_wh(
    pos,
    dock,
    wind,
    power_w_at,
    v_air,
    hotel_w,
    wind_model=None,
    segment_m=1000.0,
    start_time_s=0.0,
    solar_w: Union[float, Callable[[np.ndarray, float], float]] = 0.0,
    min_ground_speed_mps=1.0,
    power_derating=1.0,
):
    """Integrate return energy along the route, optionally sampling spatial/time wind.

    The constant-vector wind call remains supported. `wind_model(position, t)`
    supports forecasts/reanalysis interpolation and is evaluated at every route
    segment. `power_w_at` is assumed to return propulsion electrical power.
    """
    pos = _position("pos", pos)
    dock = _position("dock", dock)
    if dock.shape != pos.shape:
        raise ValueError("pos and dock dimensions must match")
    if not math.isfinite(v_air) or v_air <= 0.0:
        raise ValueError("v_air must be finite and positive")
    hotel_w = _nonnegative("hotel_w", hotel_w)
    if not callable(solar_w):
        solar_w = _nonnegative("solar_w", solar_w)
    _nonnegative("segment_m", segment_m)
    _nonnegative("min_ground_speed_mps", min_ground_speed_mps)
    if segment_m <= 0.0 or min_ground_speed_mps <= 0.0:
        raise ValueError("segment_m and min_ground_speed_mps must be positive")
    if not 0.0 < power_derating <= 1.0:
        raise ValueError("power_derating must be in (0, 1]")
    if not math.isfinite(start_time_s):
        raise ValueError("start_time_s must be finite")
    delta = dock - pos
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-9:
        return 0.0
    direction = delta / distance
    count = max(1, int(math.ceil(distance / segment_m)))
    segment_length = distance / count
    power_w = _power(power_w_at, v_air) / power_derating + hotel_w
    total_wh = 0.0
    elapsed_s = 0.0
    for index in range(count):
        fraction = (index + 0.5) / count
        sample_pos = pos + delta * fraction
        sample_time = start_time_s + elapsed_s
        wind_vector = _wind_at(wind, wind_model, sample_pos, sample_time)
        ground_speed = float(v_air + np.dot(wind_vector, direction))
        if ground_speed < min_ground_speed_mps:
            return float("inf")
        segment_time = segment_length / ground_speed
        solar = _nonnegative(
            "solar_w",
            solar_w(sample_pos.copy(), sample_time) if callable(solar_w) else solar_w,
        )
        total_wh += max(power_w - solar, 0.0) * segment_time / 3600.0
        elapsed_s += segment_time
    return float(total_wh)


def _integrated_solar(solar_w, time_s):
    if not callable(solar_w):
        return _nonnegative("solar_w", solar_w) * time_s / 3600.0
    if time_s <= 0.0:
        return 0.0
    steps = max(1, int(math.ceil(time_s / 60.0)))
    times = np.linspace(0.0, time_s, steps + 1)
    values = np.asarray([_nonnegative("solar_w", solar_w(float(t))) for t in times])
    return float(np.trapezoid(values, times) / 3600.0)


def point_of_no_return(
    E_wh,
    reserve_wh,
    pos,
    vel_out,
    dock,
    wind,
    power_w_at,
    v_air,
    hotel_w,
    loiter_w,
    solar_w: Union[float, Callable[[float], float]] = 0.0,
    horizon_s=48 * 3600,
    dt=60.0,
    wind_model=None,
    return_segment_m=1000.0,
    min_ground_speed_mps=1.0,
    return_power_derating=1.0,
):
    """Find first outbound time when energy above reserve no longer covers return.

    Outbound position is propagated with the specified ground-velocity vector.
    Solar may be a scalar W value or a function of elapsed seconds. The returned
    position is linearly interpolated within the first threshold-crossing step.
    """
    E_wh = _nonnegative("E_wh", E_wh)
    reserve_wh = _nonnegative("reserve_wh", reserve_wh)
    if reserve_wh > E_wh:
        raise ValueError("reserve_wh cannot exceed E_wh")
    pos = _position("pos", pos)
    vel_out = _position("vel_out", vel_out)
    dock = _position("dock", dock)
    if pos.shape != vel_out.shape or pos.shape != dock.shape:
        raise ValueError("pos, vel_out and dock dimensions must match")
    for name, value in (("horizon_s", horizon_s), ("dt", dt)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("{} must be finite and positive".format(name))
    loiter_w = _nonnegative("loiter_w", loiter_w)
    if callable(solar_w):
        solar_function = solar_w
    else:
        solar_constant = _nonnegative("solar_w", solar_w)
        solar_function = lambda _t: solar_constant

    def margin_at(time_s):
        outbound_pos = pos + vel_out * time_s
        solar_wh = _integrated_solar(solar_function, time_s)
        remaining = max(E_wh - reserve_wh - loiter_w * time_s / 3600.0 + solar_wh, 0.0)
        need = return_energy_wh(
            outbound_pos, dock, wind, power_w_at, v_air, hotel_w,
            wind_model=wind_model, segment_m=return_segment_m,
            start_time_s=time_s,
            solar_w=lambda _position, route_time: solar_function(route_time),
            min_ground_speed_mps=min_ground_speed_mps,
            power_derating=return_power_derating,
        )
        return remaining - need, outbound_pos, need, remaining

    margin0, _, return_wh0, remaining0 = margin_at(0.0)
    if margin0 <= 0.0:
        return dict(
            time_to_pnr_s=0.0, pnr_pos=pos.tolist(), margin_wh_now=margin0,
            must_turn_now=True, return_energy_wh=return_wh0,
            energy_above_reserve_wh=remaining0,
        )

    previous_t = 0.0
    previous_margin = margin0
    t = 0.0
    while t < horizon_s:
        t = min(t + dt, horizon_s)
        margin, _, _, _ = margin_at(t)
        if margin <= 0.0:
            denominator = previous_margin - margin
            fraction = previous_margin / denominator if denominator > 0 else 1.0
            crossing_t = previous_t + float(np.clip(fraction, 0.0, 1.0)) * (t - previous_t)
            crossing_pos = pos + vel_out * crossing_t
            _, _, crossing_return_wh, crossing_remaining_wh = margin_at(crossing_t)
            return dict(
                time_to_pnr_s=float(crossing_t),
                pnr_pos=crossing_pos.tolist(),
                margin_wh_now=margin0,
                must_turn_now=False,
                return_energy_wh=crossing_return_wh,
                energy_above_reserve_wh=crossing_remaining_wh,
            )
        previous_t, previous_margin = t, margin
    return dict(
        time_to_pnr_s=float("inf"),
        pnr_pos=None,
        margin_wh_now=margin0,
        must_turn_now=False,
        return_energy_wh=return_wh0,
        energy_above_reserve_wh=remaining0,
    )


def relief_trigger(
    time_to_pnr_s,
    relief_dist_m,
    relief_speed_ms,
    relief_gs_wind=0.0,
    buffer_s=3600.0,
):
    """Trigger relief when ETA plus reserve buffer meets or exceeds time to PNR."""
    if math.isnan(time_to_pnr_s) or time_to_pnr_s < 0.0:
        raise ValueError("time_to_pnr_s must be non-negative or infinity")
    _nonnegative("relief_dist_m", relief_dist_m)
    _nonnegative("relief_speed_ms", relief_speed_ms)
    if not math.isfinite(relief_gs_wind) or not math.isfinite(buffer_s) or buffer_s < 0:
        raise ValueError("relief wind and buffer must be finite; buffer non-negative")
    groundspeed = relief_speed_ms + relief_gs_wind
    eta = float("inf") if groundspeed < 1.0 else relief_dist_m / groundspeed
    return bool(time_to_pnr_s <= eta + buffer_s), float(eta)


if __name__ == "__main__":
    power = lambda speed: 108.0 + 0.9 * (speed - 8.0) ** 2 * 3.0
    result = point_of_no_return(
        E_wh=3000.0, reserve_wh=500.0, pos=(0, 0), vel_out=(-2.0, 0.0),
        dock=(300e3, 0.0), wind=(8.0, 0.0), power_w_at=power,
        v_air=10.0, hotel_w=21.0, loiter_w=140.0,
    )
    print(result, relief_trigger(result["time_to_pnr_s"], 25e3, 9.0))
