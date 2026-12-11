"""Civilian SITL replay metrics with an optional native backend."""

from importlib import import_module
import math


try:
    _native = import_module("._avionics_core", __name__)
except ModuleNotFoundError as error:
    if error.name != f"{__name__}._avionics_core":
        raise
    _native = None


def backend():
    return "cpp" if _native is not None else "python"


def _triplet(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("expected a numeric NED triplet")
    result = tuple(map(float, values))
    if len(result) != 3 or not all(map(math.isfinite, result)):
        raise ValueError("expected a finite NED triplet")
    return result


def _nonnegative(name, value):
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def closest_approach(position_a, velocity_a, position_b, velocity_b, horizon_s=180.0):
    """Return time, horizontal separation and vertical separation for two recorded tracks."""
    vectors = tuple(map(_triplet, (position_a, velocity_a, position_b, velocity_b)))
    horizon_s = _nonnegative("horizon_s", horizon_s)
    if _native is not None:
        return _native.closest_approach(*vectors, horizon_s)

    import numpy as np
    from swarmos_flight.deconflict import cpa

    return cpa(*map(np.asarray, vectors), horizon=horizon_s)


def energy_margin_wh(position, home, wind, airspeed_mps, propulsion_w, hotel_w,
                     remaining_wh, reserve_wh, min_ground_speed_mps=1.0):
    """Return remaining energy minus reserve and estimated return energy in constant wind."""
    vectors = tuple(map(_triplet, (position, home, wind)))
    airspeed_mps = _nonnegative("airspeed_mps", airspeed_mps)
    min_ground_speed_mps = _nonnegative("min_ground_speed_mps", min_ground_speed_mps)
    if airspeed_mps == 0.0 or min_ground_speed_mps == 0.0:
        raise ValueError("airspeed and minimum ground speed must be positive")
    propulsion_w = _nonnegative("propulsion_w", propulsion_w)
    hotel_w = _nonnegative("hotel_w", hotel_w)
    available = _nonnegative("remaining_wh", remaining_wh) - _nonnegative("reserve_wh", reserve_wh)
    if _native is not None:
        required = _native.return_energy_wh(
            *vectors, airspeed_mps, propulsion_w, hotel_w, min_ground_speed_mps,
        )
    else:
        from swarmos_flight.pnr_calculator import return_energy_wh

        distance = math.dist(*vectors[:2])
        required = return_energy_wh(
            *vectors, lambda _: propulsion_w, airspeed_mps, hotel_w,
            segment_m=max(distance, 1000.0), min_ground_speed_mps=min_ground_speed_mps,
        )
    return available - required


def logged_setpoint_fresh(velocity, age_s, timeout_s):
    """Classify a recorded velocity setpoint using the Python watchdog's strict timeout."""
    try:
        velocity = _triplet(velocity)
        age_s = _nonnegative("age_s", age_s)
        timeout_s = _nonnegative("timeout_s", timeout_s)
    except (TypeError, ValueError, OverflowError):
        return False
    if _native is not None:
        return _native.logged_setpoint_fresh(velocity, age_s, timeout_s)
    return timeout_s > 0.0 and age_s <= timeout_s
