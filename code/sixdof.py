"""Rigid-body flight dynamics and legacy PRIME-OW1 stability analysis.

The nonlinear model is a 6-DOF rigid-body model in NED/body coordinates. Aero
derivatives and structural limits are configuration inputs, not certification
data: they must be replaced with measured or validated aircraft values before
the results are used for flight release.
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, signal


G = 9.81
g = G
RHO = 1.225
AIR_VISCOSITY = 1.7894e-5
_EPS = 1e-9


def _finite_positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("{} must be finite and positive".format(name))
    return value


def _vector(name: str, value: Sequence[float], size: int) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError("{} must be a finite vector of shape ({},)".format(name, size))
    return result


@dataclass(frozen=True)
class SafetyEnvelope:
    """Aircraft-specific load limits; omitted limits are deliberately not inferred."""

    max_dynamic_pressure_pa: Optional[float] = None
    max_root_bending_nm: Optional[float] = None
    flutter_speed_mps: Optional[float] = None
    flutter_speed_margin: Optional[float] = None

    def __post_init__(self) -> None:
        for name in ("max_dynamic_pressure_pa", "max_root_bending_nm", "flutter_speed_mps"):
            value = getattr(self, name)
            if value is not None:
                _finite_positive(name, value)
        if self.flutter_speed_margin is not None:
            if not math.isfinite(self.flutter_speed_margin) or not 0.0 < self.flutter_speed_margin < 1.0:
                raise ValueError("flutter_speed_margin must be between zero and one")
        if (self.flutter_speed_mps is None) != (self.flutter_speed_margin is None):
            raise ValueError("flutter speed and its margin must be configured together")

    @property
    def complete(self) -> bool:
        return (
            self.max_dynamic_pressure_pa is not None
            and self.max_root_bending_nm is not None
            and self.flutter_speed_mps is not None
            and self.flutter_speed_margin is not None
        )


@dataclass(frozen=True)
class SixDOFConfig:
    """Geometry, inertia and coefficient data for the nonlinear aircraft model.

    The default aerodynamic derivatives are first-cut subsonic estimates. Supply
    aircraft-specific values from identification, validated analysis or test.
    Inertia is mandatory because the repository contains no verified inertia data.
    """

    mass_kg: float
    wing_area_m2: float
    span_m: float
    mean_chord_m: float
    inertia_kg_m2: Tuple[Tuple[float, float, float], ...]
    cd0_reference: float = 0.016
    reference_reynolds: float = 300000.0
    viscous_drag_fraction: float = 0.75
    oswald_efficiency: float = 0.85
    cl_max: float = 1.2
    alpha_stall_rad: float = math.radians(14.0)
    stall_drag_gain: float = 0.8
    cy_beta: float = -0.5
    cy_p: float = 0.0
    cy_r: float = 0.0
    cy_da: float = 0.0
    cy_de: float = 0.0
    cy_dr: float = 0.15
    cl_beta: float = -0.08
    cl_p: float = -0.45
    cl_r: float = 0.15
    cl_da: float = 0.08
    cl_de: float = 0.25
    cl_dr: float = 0.02
    cm0: float = 0.0
    cm_alpha: float = -0.5
    cm_q: float = -8.0
    cm_da: float = 0.0
    cm_de: float = -0.8
    cm_dr: float = 0.0
    cn_beta: float = 0.08
    cn_p: float = -0.03
    cn_r: float = -0.12
    cn_da: float = 0.01
    cn_de: float = 0.0
    cn_dr: float = -0.06
    safety: SafetyEnvelope = field(default_factory=SafetyEnvelope)

    def __post_init__(self) -> None:
        for name in ("mass_kg", "wing_area_m2", "span_m", "mean_chord_m",
                     "reference_reynolds", "oswald_efficiency", "cl_max",
                     "alpha_stall_rad"):
            _finite_positive(name, getattr(self, name))
        if not math.isfinite(self.cd0_reference) or self.cd0_reference < 0.0:
            raise ValueError("cd0_reference must be finite and non-negative")
        if not 0.0 <= self.viscous_drag_fraction <= 1.0:
            raise ValueError("viscous_drag_fraction must be between zero and one")
        if not math.isfinite(self.stall_drag_gain) or self.stall_drag_gain < 0.0:
            raise ValueError("stall_drag_gain must be finite and non-negative")
        inertia = np.asarray(self.inertia_kg_m2, dtype=float)
        if inertia.shape != (3, 3) or not np.all(np.isfinite(inertia)):
            raise ValueError("inertia_kg_m2 must be a finite 3x3 matrix")
        if not np.allclose(inertia, inertia.T, rtol=0.0, atol=1e-10):
            raise ValueError("inertia_kg_m2 must be symmetric")
        if np.min(np.linalg.eigvalsh(inertia)) <= 0.0:
            raise ValueError("inertia_kg_m2 must be positive definite")
        if not isinstance(self.safety, SafetyEnvelope):
            raise TypeError("safety must be a SafetyEnvelope")

    @property
    def aspect_ratio(self) -> float:
        return self.span_m ** 2 / self.wing_area_m2

    @property
    def inertia(self) -> np.ndarray:
        return np.asarray(self.inertia_kg_m2, dtype=float)


@dataclass(frozen=True)
class ControlInputs:
    """Control-surface angles in radians and body-axis thrust in newtons."""

    aileron_rad: float = 0.0
    elevator_rad: float = 0.0
    rudder_rad: float = 0.0
    thrust_n: float = 0.0

    def __post_init__(self) -> None:
        values = (self.aileron_rad, self.elevator_rad, self.rudder_rad, self.thrust_n)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("control inputs must be finite")
        if self.thrust_n < 0.0:
            raise ValueError("thrust_n cannot be negative")


@dataclass(frozen=True)
class AeroState:
    dynamic_pressure_pa: float
    reynolds_number: float
    alpha_rad: float
    beta_rad: float
    cl: float
    cd: float
    cy: float
    force_body_n: Tuple[float, float, float]
    moment_body_nm: Tuple[float, float, float]
    lift_n: float
    drag_n: float


def _flat_plate_skin_friction(reynolds: float, transition_fraction: float = 0.08) -> float:
    """Area-averaged laminar/turbulent flat-plate Cf used for Re drag scaling."""
    if not math.isfinite(reynolds) or reynolds <= 0.0:
        raise ValueError("Reynolds number must be finite and positive")
    if not 0.0 <= transition_fraction <= 1.0:
        raise ValueError("transition_fraction must be between zero and one")
    cf_laminar = 1.328 / math.sqrt(reynolds)
    cf_turbulent = 0.455 / math.log10(reynolds) ** 2.58 if reynolds > 1.0 else cf_laminar
    return transition_fraction * cf_laminar + (1.0 - transition_fraction) * cf_turbulent


def reynolds_dependent_polar(
    config: SixDOFConfig,
    alpha_rad: float,
    beta_rad: float,
    airspeed_mps: float,
    body_rates_rad_s: Sequence[float] = (0.0, 0.0, 0.0),
    controls: ControlInputs = ControlInputs(),
    density_kg_m3: float = RHO,
    viscosity_pa_s: float = AIR_VISCOSITY,
) -> AeroState:
    """Compute a configurable low-speed aerodynamic force/moment estimate.

    Lift uses finite-wing attached-flow slope with smooth CL saturation. Profile
    drag varies with Reynolds number through a flat-plate Cf ratio; this is a
    preliminary polar, not a substitute for measured section/airframe polars.
    """
    for name, value in (("alpha_rad", alpha_rad), ("beta_rad", beta_rad)):
        if not math.isfinite(value):
            raise ValueError("{} must be finite".format(name))
    _finite_positive("density_kg_m3", density_kg_m3)
    _finite_positive("viscosity_pa_s", viscosity_pa_s)
    if not math.isfinite(airspeed_mps) or airspeed_mps < 0.0:
        raise ValueError("airspeed_mps must be finite and non-negative")
    rates = _vector("body_rates_rad_s", body_rates_rad_s, 3)
    if airspeed_mps <= _EPS:
        return AeroState(0.0, 0.0, alpha_rad, beta_rad, 0.0, 0.0, 0.0,
                         (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0)

    qbar = 0.5 * density_kg_m3 * airspeed_mps ** 2
    reynolds = density_kg_m3 * airspeed_mps * config.mean_chord_m / viscosity_pa_s
    ar = config.aspect_ratio
    cl_alpha = 2.0 * math.pi * ar / (ar + 2.0)
    cl_linear = cl_alpha * alpha_rad
    cl = config.cl_max * math.tanh(cl_linear / config.cl_max)
    cl += config.cl_de * cl_alpha * controls.elevator_rad
    cl = config.cl_max * math.tanh(cl / config.cl_max)

    cf_ratio = (
        _flat_plate_skin_friction(reynolds)
        / _flat_plate_skin_friction(config.reference_reynolds)
    )
    cd0 = config.cd0_reference * (
        1.0 - config.viscous_drag_fraction + config.viscous_drag_fraction * cf_ratio
    )
    cd_induced = cl ** 2 / (math.pi * config.oswald_efficiency * ar)
    stall_excess = max(abs(alpha_rad) - config.alpha_stall_rad, 0.0)
    cd = cd0 + cd_induced + config.stall_drag_gain * stall_excess ** 2

    p_hat = rates[0] * config.span_m / (2.0 * airspeed_mps)
    q_hat = rates[1] * config.mean_chord_m / (2.0 * airspeed_mps)
    r_hat = rates[2] * config.span_m / (2.0 * airspeed_mps)
    cy = (
        config.cy_beta * beta_rad + config.cy_p * p_hat + config.cy_r * r_hat
        + config.cy_da * controls.aileron_rad + config.cy_de * controls.elevator_rad
        + config.cy_dr * controls.rudder_rad
    )
    cl_roll = (
        config.cl_beta * beta_rad + config.cl_p * p_hat + config.cl_r * r_hat
        + config.cl_da * controls.aileron_rad + config.cl_de * controls.elevator_rad
        + config.cl_dr * controls.rudder_rad
    )
    cm = (
        config.cm0 + config.cm_alpha * alpha_rad + config.cm_q * q_hat
        + config.cm_da * controls.aileron_rad + config.cm_de * controls.elevator_rad
        + config.cm_dr * controls.rudder_rad
    )
    cn = (
        config.cn_beta * beta_rad + config.cn_p * p_hat + config.cn_r * r_hat
        + config.cn_da * controls.aileron_rad + config.cn_de * controls.elevator_rad
        + config.cn_dr * controls.rudder_rad
    )

    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    cb, sb = math.cos(beta_rad), math.sin(beta_rad)
    cx = -cd * ca * cb + cy * sb - cl * sa * cb
    cy_body = -cd * ca * sb + cy * cb - cl * sa * sb
    cz = -cd * sa - cl * ca
    force = qbar * config.wing_area_m2 * np.array([cx, cy_body, cz])
    moments = qbar * config.wing_area_m2 * np.array([
        config.span_m * cl_roll,
        config.mean_chord_m * cm,
        config.span_m * cn,
    ])
    return AeroState(
        dynamic_pressure_pa=qbar,
        reynolds_number=reynolds,
        alpha_rad=alpha_rad,
        beta_rad=beta_rad,
        cl=cl,
        cd=cd,
        cy=cy,
        force_body_n=tuple(float(x) for x in force),
        moment_body_nm=tuple(float(x) for x in moments),
        lift_n=float(qbar * config.wing_area_m2 * cl),
        drag_n=float(qbar * config.wing_area_m2 * cd),
    )


def quaternion_to_dcm_body_to_ned(quaternion: Sequence[float]) -> np.ndarray:
    """Direction cosine matrix from scalar-first body-to-NED quaternion."""
    q = _vector("quaternion", quaternion, 4)
    norm = float(np.linalg.norm(q))
    if norm <= _EPS:
        raise ValueError("quaternion norm must be nonzero")
    w, x, y, z = q / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])


def _quaternion_rate(quaternion: np.ndarray, rates: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    p, q, r = rates
    return 0.5 * np.array([
        -x * p - y * q - z * r,
        w * p + y * r - z * q,
        w * q + z * p - x * r,
        w * r + x * q - y * p,
    ])


def root_bending_moment(lift_n: float, span_m: float) -> float:
    """Elliptically distributed symmetric wing-lift root moment magnitude."""
    if not math.isfinite(lift_n):
        raise ValueError("lift_n must be finite")
    _finite_positive("span_m", span_m)
    return abs(lift_n) * span_m / (3.0 * math.pi)


def evaluate_safety_envelope(
    config: SixDOFConfig, airspeed_mps: float, dynamic_pressure_pa: float, lift_n: float
) -> dict:
    """Evaluate configured q, wing-root bending and measured flutter-speed limits."""
    for name, value in (("airspeed_mps", airspeed_mps),
                        ("dynamic_pressure_pa", dynamic_pressure_pa),
                        ("lift_n", lift_n)):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("{} must be finite and non-negative".format(name))
    limits = config.safety
    bending = root_bending_moment(lift_n, config.span_m)
    metrics = {
        "dynamic_pressure_pa": float(dynamic_pressure_pa),
        "root_bending_moment_nm": float(bending),
        "airspeed_mps": float(airspeed_mps),
        "configured": limits.complete,
    }
    checks = {}
    if limits.max_dynamic_pressure_pa is not None:
        checks["dynamic_pressure"] = dynamic_pressure_pa <= limits.max_dynamic_pressure_pa
    if limits.max_root_bending_nm is not None:
        checks["root_bending"] = bending <= limits.max_root_bending_nm
    if limits.flutter_speed_mps is not None:
        checks["flutter_speed"] = airspeed_mps <= (
            limits.flutter_speed_margin * limits.flutter_speed_mps
        )
    metrics["checks"] = checks
    metrics["violations"] = [name for name, passed in checks.items() if not passed]
    metrics["within_limits"] = limits.complete and not metrics["violations"]
    return metrics


def assert_within_safety_envelope(config: SixDOFConfig, metrics: dict) -> None:
    """Fail closed if limits are incomplete or any configured guardrail is exceeded."""
    if not config.safety.complete:
        raise ValueError("all q, root-bending and flutter limits must be configured")
    if metrics.get("violations"):
        raise RuntimeError("aircraft safety-envelope violation: {}".format(
            ", ".join(metrics["violations"])
        ))


def sixdof_rhs(
    time_s: float,
    state: Sequence[float],
    controls: ControlInputs,
    config: SixDOFConfig,
    wind_ned_mps: Sequence[float] = (0.0, 0.0, 0.0),
    density_kg_m3: float = RHO,
    viscosity_pa_s: float = AIR_VISCOSITY,
    gravity_mps2: float = G,
    enforce_safety: bool = False,
) -> np.ndarray:
    """Nonlinear 6-DOF equations in NED/body axes.

    State order: NED position (3), body velocity (u,v,w), body-to-NED
    scalar-first quaternion (w,x,y,z), then body rates (p,q,r). Wind is a NED
    velocity vector. `enforce_safety=True` requires all aircraft limits to be
    supplied and terminates the derivative evaluation on an envelope violation.
    """
    if not math.isfinite(time_s):
        raise ValueError("time_s must be finite")
    y = _vector("state", state, 13)
    wind = _vector("wind_ned_mps", wind_ned_mps, 3)
    if not math.isfinite(gravity_mps2) or gravity_mps2 <= 0.0:
        raise ValueError("gravity_mps2 must be finite and positive")
    pos_ned, vel_body = y[:3], y[3:6]
    quaternion = y[6:10]
    rates = y[10:13]
    qnorm = float(np.linalg.norm(quaternion))
    if qnorm <= _EPS:
        raise ValueError("state quaternion norm must be nonzero")
    quaternion = quaternion / qnorm
    body_to_ned = quaternion_to_dcm_body_to_ned(quaternion)
    wind_body = body_to_ned.T @ wind
    air_velocity_body = vel_body - wind_body
    airspeed = float(np.linalg.norm(air_velocity_body))
    alpha = math.atan2(air_velocity_body[2], air_velocity_body[0]) if airspeed > _EPS else 0.0
    beta = math.asin(float(np.clip(air_velocity_body[1] / airspeed, -1.0, 1.0))) if airspeed > _EPS else 0.0
    aero = reynolds_dependent_polar(
        config, alpha, beta, airspeed, rates, controls, density_kg_m3, viscosity_pa_s
    )
    if enforce_safety:
        checks = evaluate_safety_envelope(
            config, airspeed, aero.dynamic_pressure_pa, aero.lift_n
        )
        assert_within_safety_envelope(config, checks)

    force_body = np.asarray(aero.force_body_n) + np.array([controls.thrust_n, 0.0, 0.0])
    gravity_ned = np.array([0.0, 0.0, gravity_mps2])
    gravity_body = body_to_ned.T @ gravity_ned
    velocity_rate = force_body / config.mass_kg + gravity_body - np.cross(rates, vel_body)

    moment_body = np.asarray(aero.moment_body_nm)
    angular_momentum = config.inertia @ rates
    angular_rate = np.linalg.solve(
        config.inertia, moment_body - np.cross(rates, angular_momentum)
    )
    position_rate = body_to_ned @ vel_body + wind
    return np.concatenate((
        position_rate,
        velocity_rate,
        _quaternion_rate(quaternion, rates),
        angular_rate,
    ))


def dryden(U: float, V: float, h: float = 100.0):
    """Legacy one-sided angular-frequency Dryden spectra and turbulence sigmas."""
    _finite_positive("U", U)
    _finite_positive("V", V)
    _finite_positive("h", h)
    sw = 0.06 * U
    su = sv = sw / ((0.177 + 0.000823 * h) ** 0.4)
    Lw = h
    Lu = Lv = min(h / ((0.177 + 0.000823 * h) ** 1.2), 533.0)
    omega = np.logspace(-3, 2, 4000)
    Pu = su ** 2 * (2.0 * Lu / (np.pi * V)) / (1.0 + (Lu * omega / V) ** 2)

    def spectrum(sigma: float, length: float) -> np.ndarray:
        x = length * omega / V
        return sigma ** 2 * (length / (np.pi * V)) * (1.0 + 3.0 * x ** 2) / (1.0 + x ** 2) ** 2

    return omega, Pu, spectrum(sw, Lw), spectrum(sv, Lv), (su, sw, sv)


def von_karman(
    U: float,
    V: float,
    h: float = 100.0,
    sigma_u: Optional[float] = None,
    sigma_v: Optional[float] = None,
    sigma_w: Optional[float] = None,
):
    """Von Karman temporal PSDs using explicit turbulence intensities and length scales.

    The altitude-based scale/intensity defaults are preliminary atmospheric
    turbulence estimates; ocean-surface spectra should be identified from site data.
    """
    _finite_positive("U", U)
    _finite_positive("V", V)
    _finite_positive("h", h)
    base_sigma = 0.06 * U
    sigmas = (
        base_sigma if sigma_u is None else _finite_positive("sigma_u", sigma_u),
        base_sigma if sigma_v is None else _finite_positive("sigma_v", sigma_v),
        base_sigma if sigma_w is None else _finite_positive("sigma_w", sigma_w),
    )
    lengths = (2.0 * h, h, h)
    omega = np.logspace(-3, 2, 4000)
    spatial = omega / V
    factor = 1.339
    x = factor * lengths[0] * spatial
    pu = 2.0 * sigmas[0] ** 2 * lengths[0] / (np.pi * V) / (1.0 + x ** 2) ** (5.0 / 6.0)

    def transverse(sigma: float, length: float) -> np.ndarray:
        xt = factor * length * spatial
        return (
            sigma ** 2 * length / (np.pi * V)
            * (1.0 + (8.0 / 3.0) * xt ** 2) / (1.0 + xt ** 2) ** (11.0 / 6.0)
        )

    return omega, pu, transverse(sigmas[1], lengths[1]), transverse(sigmas[2], lengths[2]), sigmas


class DrydenGust:
    """Seedable continuous Dryden shaping filters sampled at caller-selected dt.

    Output is longitudinal/lateral/vertical gust velocity in m/s. Keep dt small
    relative to the shortest configured turbulence time constant.
    """

    def __init__(
        self,
        airspeed_mps: float,
        wind_speed_mps: float,
        altitude_m: float = 100.0,
        rng: Optional[np.random.Generator] = None,
        sigmas_mps: Optional[Sequence[float]] = None,
    ):
        self.airspeed = _finite_positive("airspeed_mps", airspeed_mps)
        self.wind_speed = _finite_positive("wind_speed_mps", wind_speed_mps)
        self.altitude = _finite_positive("altitude_m", altitude_m)
        _, _, _, _, defaults = dryden(self.wind_speed, self.airspeed, self.altitude)
        default_uvw = (defaults[0], defaults[2], defaults[1])
        self.sigmas = _vector(
            "sigmas_mps", default_uvw if sigmas_mps is None else sigmas_mps, 3
        )
        if np.any(self.sigmas < 0.0):
            raise ValueError("sigmas_mps must be non-negative")
        self.rng = rng if rng is not None else np.random.default_rng()
        self.states = [np.zeros(1), np.zeros(2), np.zeros(2)]
        self._dt = None
        self._discrete_filters = None

    def _continuous_filter(self, axis: int):
        Lu = Lv = min(self.altitude / ((0.177 + 0.000823 * self.altitude) ** 1.2), 533.0)
        Lw = self.altitude
        sigma, length = ((self.sigmas[0], Lu), (self.sigmas[1], Lv),
                         (self.sigmas[2], Lw))[axis]
        tau = length / self.airspeed
        if axis == 0:
            gain = sigma * math.sqrt(2.0 * length / (math.pi * self.airspeed))
            return (
                np.array([[-1.0 / tau]]),
                np.array([[1.0 / tau]]),
                np.array([[gain]]),
                np.zeros((1, 1)),
            )
        gain = sigma * math.sqrt(length / (math.pi * self.airspeed))
        return (
            np.array([[-1.0 / tau, 0.0], [1.0 / tau, -1.0 / tau]]),
            np.array([[1.0 / tau], [0.0]]),
            np.array([[gain * math.sqrt(3.0), gain * (1.0 - math.sqrt(3.0))]]),
            np.zeros((1, 1)),
        )

    def _prepare_filters(self, dt: float) -> None:
        discrete = []
        for axis in range(3):
            a, b, c, d = self._continuous_filter(axis)
            ad, _, cd, dd, _ = signal.cont2discrete((a, b, c, d), dt, method="zoh")
            covariance = linalg.solve_continuous_lyapunov(a, -math.pi * (b @ b.T))
            covariance_d = covariance - ad @ covariance @ ad.T
            covariance_d = 0.5 * (covariance_d + covariance_d.T)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance_d)
            noise_factor = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0.0)))
            discrete.append((ad, cd, dd, noise_factor))
        self._dt = dt
        self._discrete_filters = discrete

    def step(self, dt: float) -> np.ndarray:
        _finite_positive("dt", dt)
        if self._dt != dt:
            self._prepare_filters(dt)
        output = []
        for axis, (ad, cd, dd, noise_factor) in enumerate(self._discrete_filters):
            noise = noise_factor @ self.rng.normal(size=noise_factor.shape[1])
            self.states[axis] = ad @ self.states[axis] + noise
            output.append(float((cd @ self.states[axis] + dd[:, 0] * 0.0)[0]))
        return np.asarray(output)


def modes(A):
    """Return modal frequency/damping for complex pairs and real eigenvalues."""
    matrix = np.asarray(A, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.all(np.isfinite(matrix)):
        raise ValueError("A must be a finite square matrix")
    ev = np.linalg.eigvals(matrix)
    out = []
    for e in ev:
        if e.imag > 1e-6:
            out.append(dict(wn=float(abs(e)), zeta=float(-e.real / abs(e))))
        elif abs(e.imag) <= 1e-6:
            out.append(dict(real=float(e.real)))
    return out


def model(ac, V, St=0.9, lt=2.4, Sv=0.5, SM=0.12):
    """Legacy trim-linearized longitudinal/lateral model; retains original outputs."""
    for name, value in (("V", V), ("St", St), ("lt", lt), ("Sv", Sv)):
        _finite_positive(name, value)
    if not math.isfinite(SM):
        raise ValueError("SM must be finite")
    m, S, b, AR = ac.mass, ac.S, ac.span, ac.AR
    for name, value in (("mass", m), ("wing area", S), ("span", b), ("aspect ratio", AR)):
        _finite_positive(name, value)
    c = b / AR
    rho = RHO
    q = 0.5 * rho * V ** 2
    CL = m * G / (q * S)
    k = ac.k
    CD = ac.CD0 + k * CL ** 2
    kx, ky = 0.25 * b / 2.0, 0.9
    Ixx, Iyy = m * kx ** 2, m * ky ** 2
    Izz = m * (kx ** 2 + ky ** 2) * 0.9
    CLa = 2.0 * np.pi * AR / (AR + 2.0)
    eta, CLat = 0.9, 3.5
    Vh = St * lt / (S * c)
    deda = 2.0 * CLa / (np.pi * AR)
    CLat_tot = CLa + eta * CLat * St / S * (1.0 - deda)
    Cma = -SM * CLat_tot
    Cmq = -2.0 * eta * CLat * Vh * lt / c
    Cmad = -2.0 * eta * CLat * Vh * (lt / c) * deda
    CDa = 2.0 * k * CL * CLat_tot
    Xu = -2.0 * q * S * CD / (m * V)
    Xw = q * S * (CL - CDa) / (m * V)
    Zu = -2.0 * q * S * CL / (m * V)
    Zw = -q * S * (CLat_tot + CD) / (m * V)
    Mw = q * S * c * Cma / (Iyy * V)
    Mq = q * S * c ** 2 * (Cmq + Cmad) / (2.0 * Iyy * V)
    A_lon = np.array([[Xu, Xw, 0.0, -G], [Zu, Zw, V, 0.0],
                      [0.0, Mw, Mq, 0.0], [0.0, 0.0, 1.0, 0.0]])
    B_lon = np.array([[-Xu, -Xw], [-Zu, -Zw], [0.0, -Mw], [0.0, 0.0]])
    Cn = np.array([[-Zu / G, -Zw / G, 0.0, 0.0]])
    Dn = np.array([[Zu / G, Zw / G]])
    Vv = Sv * lt / (S * b)
    CLav = 2.8
    Cnb = 0.8 * Vv * CLav
    Clb = -0.10
    CYb = -0.8 * Sv / S * CLav - 0.05
    lam = 0.6
    Clp = -(CLa / 12.0) * (1.0 + 3.0 * lam) / (1.0 + lam)
    Clr = CL / 4.0
    Cnp = -CL / 8.0
    Cnr = -2.0 * 0.8 * Vv * CLav * lt / b - 0.0035
    Yv = q * S * CYb / (m * V)
    Lv = q * S * b * Clb / (Ixx * V)
    Lp = q * S * b ** 2 * Clp / (2.0 * Ixx * V)
    Lr = q * S * b ** 2 * Clr / (2.0 * Ixx * V)
    Nv = q * S * b * Cnb / (Izz * V)
    Np = q * S * b ** 2 * Cnp / (2.0 * Izz * V)
    Nr = q * S * b ** 2 * Cnr / (2.0 * Izz * V)
    A_lat = np.array([[Yv, 0.0, -V, G], [Lv, Lp, Lr, 0.0],
                      [Nv, Np, Nr, 0.0], [0.0, 1.0, 0.0, 0.0]])
    B_lat = np.array([[-Yv], [-Lv], [-Nv], [0.0]])
    return dict(A_lon=A_lon, B_lon=B_lon, Cn=Cn, Dn=Dn, A_lat=A_lat,
                B_lat=B_lat, CL=CL, Cma=Cma, CLa=CLat_tot,
                I=(Ixx, Iyy, Izz), q_pa=float(q))


def rms(sys_, w, P):
    """Integrate output RMS from a frequency response and one-sided PSD."""
    omega = np.asarray(w, dtype=float)
    psd = np.asarray(P, dtype=float)
    if omega.ndim != 1 or psd.shape != omega.shape or len(omega) < 2:
        raise ValueError("w and P must be equal-length one-dimensional arrays")
    if not np.all(np.isfinite(omega)) or not np.all(np.isfinite(psd)):
        raise ValueError("w and P must be finite")
    if np.any(np.diff(omega) <= 0.0) or np.any(omega < 0.0) or np.any(psd < 0.0):
        raise ValueError("frequency must increase and PSD must be non-negative")
    if all(hasattr(sys_, name) for name in ("A", "B", "C", "D")):
        a = np.asarray(sys_.A, dtype=float)
        b = np.asarray(sys_.B, dtype=float)
        c = np.asarray(sys_.C, dtype=float)
        d = np.asarray(sys_.D, dtype=float)
        if b.shape[1] != 1 or c.shape[0] != 1:
            raise ValueError("rms currently requires a SISO state-space system")
        matrices = 1j * omega[:, None, None] * np.eye(a.shape[0]) - a
        states = np.linalg.solve(
            matrices,
            np.broadcast_to(b, (len(omega),) + b.shape),
        )
        response = (np.einsum("ij,njk->nik", c, states) + d[None, :, :]).ravel()
    else:
        _, response = signal.freqresp(sys_, omega)
        response = response.ravel()
    return float(np.sqrt(np.trapezoid(np.abs(response) ** 2 * psd, omega)))


def run_legacy_analysis(output_path: str = "sixdof_results.json") -> dict:
    """Run the original parameter sweep explicitly (never as an import side effect)."""
    try:
        from siteconf import airframe
    except ImportError as exc:
        raise ImportError("run_legacy_analysis requires code/siteconf.py on PYTHONPATH") from exc

    out = dict(
        assumptions=(
            "V-tail 0.9 m2 at 2.4 m arm, SM 12%, vertical-equivalent 0.5 m2, "
            "Clbeta -0.10, radii of gyration kx=0.25*b/2 and ky=0.9 m; "
            "sigma_w=0.06*U; Dryden low-altitude h=100 m. Estimates only."
        ),
        rows=[],
        modes={},
    )
    ac = airframe(12, 18, 14)
    for U in (6, 9, 12, 15, 18, 22):
        V = float(np.clip(U + 1.5, 8.0, 14.3))
        M = model(ac, V)
        w, Pu, Pw, Pv, _ = dryden(U, V)
        sys_n_w = signal.StateSpace(M["A_lon"], M["B_lon"][:, [1]], M["Cn"], M["Dn"][:, [1]])
        sys_n_u = signal.StateSpace(M["A_lon"], M["B_lon"][:, [0]], M["Cn"], M["Dn"][:, [0]])
        dn = math.sqrt(rms(sys_n_w, w, Pw) ** 2 + rms(sys_n_u, w, Pu) ** 2)
        C_th = np.array([[0.0, 0.0, 0.0, 1.0]])
        th = math.sqrt(
            rms(signal.StateSpace(M["A_lon"], M["B_lon"][:, [1]], C_th, [[0.0]]), w, Pw) ** 2
            + rms(signal.StateSpace(M["A_lon"], M["B_lon"][:, [0]], C_th, [[0.0]]), w, Pu) ** 2
        )
        ph = rms(signal.StateSpace(M["A_lat"], M["B_lat"],
                                   np.array([[0.0, 0.0, 0.0, 1.0]]), [[0.0]]), w, Pv)
        yaw_rate = rms(signal.StateSpace(M["A_lat"], M["B_lat"],
                                         np.array([[0.0, 0.0, 1.0, 0.0]]), [[0.0]]), w, Pv)
        H = 100.0
        gust_duration = 2.0 * H / V
        t = np.linspace(0.0, 60.0, 6000)
        gust = np.where(t <= gust_duration, 5.0 * (1.0 - np.cos(2.0 * np.pi * t / gust_duration)), 0.0)
        _, response, _ = signal.lsim(
            signal.StateSpace(M["A_lon"], M["B_lon"][:, [1]], M["Cn"], M["Dn"][:, [1]]),
            gust, t,
        )
        H_far = 12.5 * (ac.span / ac.AR)
        far_duration = 2.0 * H_far / V
        gust_velocity = 17.07 * (H_far / 106.17) ** (1.0 / 6.0)
        far_time = np.linspace(0.0, 20.0, 8000)
        far_gust = np.where(
            far_time <= far_duration,
            0.5 * gust_velocity * (1.0 - np.cos(2.0 * np.pi * far_time / far_duration)),
            0.0,
        )
        _, far_response, _ = signal.lsim(
            signal.StateSpace(M["A_lon"], M["B_lon"][:, [1]], M["Cn"], M["Dn"][:, [1]]),
            far_gust, far_time,
        )
        row = dict(
            W100=U,
            n_peak_far_gust=float(1.0 + np.max(np.abs(far_response))),
            far_gust_Ug=float(gust_velocity),
            far_gust_H=float(H_far),
            V=V,
            CL_trim=float(M["CL"]),
            dn_rms=float(dn),
            n_peak_4sigma=float(1.0 + 4.0 * dn),
            theta_rms_deg=float(np.degrees(th)),
            phi_rms_deg=float(np.degrees(ph)),
            yaw_rate_rms_dps=float(np.degrees(yaw_rate)),
            n_peak_10ms_gust=float(1.0 + np.max(np.abs(response))),
        )
        out["rows"].append(row)
        print({key: round(value, 3) for key, value in row.items()})
        if U in (9, 15):
            name = "V={:.1f}".format(V)
            out["modes"][name] = dict(
                longitudinal=modes(M["A_lon"]),
                lateral=modes(M["A_lat"]),
                Cma=float(M["Cma"]),
                Ixx_Iyy_Izz=[float(value) for value in M["I"]],
            )
            print("modes", name, out["modes"][name])
    with Path(output_path).open("w", encoding="utf-8") as result_file:
        json.dump(out, result_file, indent=1)
    return out


if __name__ == "__main__":
    run_legacy_analysis()
