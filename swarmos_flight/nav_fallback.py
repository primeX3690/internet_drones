"""GPS-denied NED navigation with a sensor-selective error-state EKF.

The filter fuses inertial acceleration, GNSS position, barometric altitude,
magnetic heading and optical-flow ground velocity. Wind is estimated when
airspeed and heading are available (or accepted as a direct observation).
Measurements are optional so PX4 integrations can omit unsupported sensors.
"""

import math

import numpy as np


_STATE_SIZE = 12
_POS = slice(0, 3)
_VEL = slice(3, 6)
_BIAS = slice(6, 9)
_WIND = slice(9, 11)
_YAW = 11


def _finite_vector(name, value, size):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError("{} must be a finite vector of shape ({},)".format(name, size))
    return result


def _wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def synthetic_nav_sample(gps, heading_rad, *, gps_loss=False,
                         position_offset_ned_m=(0.0, 0.0, 0.0), compass_bias_rad=0.0):
    """Copy and perturb an in-memory navigation sample for offline scenarios."""
    offset = _finite_vector("position offset", position_offset_ned_m, 3)
    if not math.isfinite(heading_rad) or not math.isfinite(compass_bias_rad):
        raise ValueError("heading and compass bias must be finite")
    sample = dict(gps)
    if gps_loss:
        sample.update(fix=0, sats=0, hdop=99.0, pos=None)
    elif sample.get("pos") is not None:
        sample["pos"] = _finite_vector("gps position", sample["pos"], 3) + offset
    return sample, float(_wrap_angle(heading_rad + compass_bias_rad))


class GpsMonitor:
    """GPS quality/innovation monitor with a configurable consecutive-fault latch."""

    def __init__(self, sats_min=6, hdop_max=3.0, gate_m=15.0, bad_ticks=3):
        if sats_min < 1 or hdop_max <= 0 or gate_m <= 0 or bad_ticks < 1:
            raise ValueError("GPS monitor limits must be positive")
        self.sats_min = int(sats_min)
        self.hdop_max = float(hdop_max)
        self.gate = float(gate_m)
        self.bad_ticks = int(bad_ticks)
        self.bad = 0
        self.measurement_valid = False

    def update(self, gps, predicted, sigma):
        if not isinstance(gps, dict):
            raise TypeError("gps must be a mapping")
        pos = gps.get("pos")
        fix = gps.get("fix", 0)
        sats = gps.get("sats", 0)
        hdop = gps.get("hdop", float("inf"))
        position_valid = False
        if pos is not None:
            try:
                pos = _finite_vector("gps.pos", pos, 3)
                position_valid = True
            except ValueError:
                position_valid = False
        ok = (
            position_valid
            and fix >= 3
            and sats >= self.sats_min
            and math.isfinite(float(hdop))
            and 0.0 < hdop <= self.hdop_max
        )
        if ok and position_valid and pos is not None and predicted is not None:
            predicted = _finite_vector("predicted", predicted, 3)
            if not math.isfinite(sigma) or sigma < 0:
                raise ValueError("sigma must be finite and non-negative")
            ok = np.linalg.norm(pos[:2] - predicted[:2]) <= self.gate + 3.0 * sigma
        self.measurement_valid = bool(ok)
        self.bad = 0 if ok else self.bad + 1
        # A usable-fix innovation outlier is debounced to avoid mode chatter;
        # an absent/invalid fix still causes an immediate navigation fallback.
        return bool(
            position_valid and fix >= 3 and self.bad < self.bad_ticks
        )


class NavManager:
    """NED EKF; update retains the legacy return tuple and GPS/VIO state labels.

    `flow_v` is horizontal ground velocity in m/s (optical flow must already be
    corrected for range and attitude). `alt` is barometric altitude above the
    local datum. `imu_accel_ned` is linear acceleration with gravity removed.
    """

    def __init__(
        self,
        k_dist=0.03,
        k_bias=0.0115,
        sigma_max=60.0,
        reacq_s=5.0,
        blend_s=12.0,
        accel_noise=0.8,
        accel_bias_rw=0.025,
        wind_rw=0.08,
        gps_sigma=0.8,
        flow_sigma=0.25,
        baro_sigma=0.8,
        mag_sigma_deg=8.0,
        max_reacq_correction_mps=4.0,
    ):
        positive = (sigma_max, reacq_s, blend_s, accel_noise, accel_bias_rw,
                    wind_rw, gps_sigma, flow_sigma, baro_sigma, mag_sigma_deg)
        positive = positive + (max_reacq_correction_mps,)
        if not all(math.isfinite(x) and x > 0.0 for x in positive):
            raise ValueError("filter noise and timing parameters must be finite and positive")
        if k_dist < 0.0 or k_bias < 0.0:
            raise ValueError("uncertainty growth rates cannot be negative")
        self.mon = GpsMonitor()
        self.state = "GPS"
        self.x = np.zeros(_STATE_SIZE)
        self.P = np.diag([25.0, 25.0, 9.0, 4.0, 4.0, 2.0,
                          0.5, 0.5, 0.5, 9.0, 9.0, np.pi ** 2])
        self.pos = self.x[_POS].copy()
        self.vel = self.x[_VEL].copy()
        self.sigma = 5.0
        self.k_dist, self.k_bias, self.sigma_max = k_dist, k_bias, sigma_max
        self.reacq_s, self.blend_s = reacq_s, blend_s
        self.accel_noise = float(accel_noise)
        self.accel_bias_rw = float(accel_bias_rw)
        self.wind_rw = float(wind_rw)
        self.gps_sigma = float(gps_sigma)
        self.flow_sigma = float(flow_sigma)
        self.baro_sigma = float(baro_sigma)
        self.mag_sigma = math.radians(mag_sigma_deg)
        self.max_reacq_correction_mps = float(max_reacq_correction_mps)
        self.t_vio = 0.0
        self.dist = 0.0
        self.good_s = 0.0
        self.offset = np.zeros(3)
        self.init = False
        self.events = []
        self.t = 0.0
        self.max_corr = 0.0
        self.blend_left = 0.0
        self.last_rejections = []
        self._last_flow = None

    def _measurement_update(self, residual, H, R, gate=None, label="measurement"):
        residual = np.asarray(residual, dtype=float).reshape(-1)
        H = np.asarray(H, dtype=float)
        R = np.asarray(R, dtype=float)
        if H.shape != (len(residual), _STATE_SIZE) or R.shape != (len(residual), len(residual)):
            raise ValueError("inconsistent EKF measurement dimensions")
        if not (np.all(np.isfinite(residual)) and np.all(np.isfinite(H)) and np.all(np.isfinite(R))):
            raise ValueError("EKF measurement must be finite")
        innovation_cov = H @ self.P @ H.T + R
        try:
            solved = np.linalg.solve(innovation_cov, residual)
            gain = np.linalg.solve(innovation_cov, H @ self.P).T
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("singular EKF innovation covariance") from exc
        mahalanobis = float(residual @ solved)
        if gate is not None and mahalanobis > gate:
            self.last_rejections.append(label)
            return False
        self.x = self.x + gain @ residual
        identity = np.eye(_STATE_SIZE)
        correction = identity - gain @ H
        self.P = correction @ self.P @ correction.T + gain @ R @ gain.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def _predict(self, dt, acceleration):
        transition = np.eye(_STATE_SIZE)
        transition[0:3, 3:6] = np.eye(3) * dt
        transition[0:3, 6:9] = -0.5 * np.eye(3) * dt * dt
        transition[3:6, 6:9] = -np.eye(3) * dt
        corrected_accel = acceleration - self.x[_BIAS]
        self.x[_POS] += self.x[_VEL] * dt + 0.5 * corrected_accel * dt * dt
        self.x[_VEL] += corrected_accel * dt
        q = np.zeros((_STATE_SIZE, _STATE_SIZE))
        q[0:3, 0:3] = np.eye(3) * (self.accel_noise ** 2 * dt ** 3 / 3.0)
        q[0:3, 3:6] = q[3:6, 0:3] = np.eye(3) * (self.accel_noise ** 2 * dt ** 2 / 2.0)
        q[3:6, 3:6] = np.eye(3) * self.accel_noise ** 2 * dt
        q[6:9, 6:9] = np.eye(3) * self.accel_bias_rw ** 2 * dt
        q[9:11, 9:11] = np.eye(2) * self.wind_rw ** 2 * dt
        q[_YAW, _YAW] = math.radians(0.5) ** 2 * dt
        self.P = transition @ self.P @ transition.T + q

    def _sync_public_state(self):
        self.pos = self.x[_POS].copy()
        self.vel = self.x[_VEL].copy()
        horizontal_cov = self.P[0:2, 0:2]
        max_variance = max(float(np.max(np.linalg.eigvalsh(horizontal_cov))), 0.0)
        self.sigma = float(math.sqrt(max_variance))

    def update(
        self,
        dt,
        gps,
        flow_v,
        alt,
        imu_accel_ned=None,
        mag_heading_rad=None,
        airspeed_mps=None,
        wind_ned=None,
    ):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if not math.isfinite(alt):
            raise ValueError("barometric altitude must be finite")
        self.t += dt
        self.last_rejections = []
        acceleration = (
            np.zeros(3) if imu_accel_ned is None
            else _finite_vector("imu_accel_ned", imu_accel_ned, 3)
        )
        prediction = self.x[_POS].copy() if self.init else None
        gps_good = self.mon.update(gps, prediction, self.sigma)
        gps_measurement_good = self.mon.measurement_valid

        if not self.init:
            if gps_measurement_good:
                self.x[_POS] = _finite_vector("gps.pos", gps["pos"], 3)
                self.init = True
            self.x[2] = -alt
            self.init = True

        self._predict(dt, acceleration)

        if flow_v is not None:
            flow = _finite_vector("flow_v", flow_v, 2)
            H = np.zeros((2, _STATE_SIZE))
            H[0, 3], H[1, 4] = 1.0, 1.0
            self._measurement_update(
                flow - self.x[3:5], H, np.eye(2) * self.flow_sigma ** 2,
                gate=25.0, label="optical_flow",
            )
            self._last_flow = flow.copy()

        H_baro = np.zeros((1, _STATE_SIZE))
        H_baro[0, 2] = -1.0
        self._measurement_update(
            np.array([alt - (-self.x[2])]), H_baro,
            np.array([[self.baro_sigma ** 2]]), gate=25.0, label="barometer",
        )

        if mag_heading_rad is not None:
            if not math.isfinite(mag_heading_rad):
                raise ValueError("mag_heading_rad must be finite")
            H_mag = np.zeros((1, _STATE_SIZE))
            H_mag[0, _YAW] = 1.0
            self._measurement_update(
                np.array([_wrap_angle(mag_heading_rad - self.x[_YAW])]),
                H_mag, np.array([[self.mag_sigma ** 2]]),
                gate=25.0, label="magnetometer",
            )

        if wind_ned is not None:
            wind = _finite_vector("wind_ned", wind_ned, 2)
            H_wind = np.zeros((2, _STATE_SIZE))
            H_wind[:, 9:11] = np.eye(2)
            self._measurement_update(
                wind - self.x[9:11], H_wind, np.eye(2) * 1.5 ** 2,
                gate=25.0, label="wind",
            )
        elif airspeed_mps is not None and flow_v is not None and mag_heading_rad is not None:
            if not math.isfinite(airspeed_mps) or airspeed_mps < 0.0:
                raise ValueError("airspeed_mps must be finite and non-negative")
            yaw = self.x[_YAW]
            measured_wind = flow_v - airspeed_mps * np.array([math.cos(yaw), math.sin(yaw)])
            H_wind = np.zeros((2, _STATE_SIZE))
            H_wind[:, 9:11] = np.eye(2)
            H_wind[0, _YAW] = airspeed_mps * math.sin(yaw)
            H_wind[1, _YAW] = -airspeed_mps * math.cos(yaw)
            self._measurement_update(
                measured_wind - self.x[9:11], H_wind,
                np.eye(2) * (self.flow_sigma ** 2 + 1.0),
                gate=25.0, label="wind_from_flow",
            )

        if gps_measurement_good and self.state == "GPS":
            gps_pos = _finite_vector("gps.pos", gps["pos"], 3)
            H_gps = np.zeros((3, _STATE_SIZE))
            H_gps[:, 0:3] = np.eye(3)
            self._measurement_update(
                gps_pos - self.x[_POS], H_gps,
                np.eye(3) * self.gps_sigma ** 2,
                gate=None, label="gps",
            )
        self._sync_public_state()

        if self.state == "GPS":
            if gps_good:
                self.good_s = 0.0
                self.dist = 0.0
                self.t_vio = 0.0
            else:
                self.state = "VIO"
                self.events.append((round(self.t, 2), "GPS->VIO"))
                self.dist = 0.0
                self.t_vio = 0.0
        elif self.state == "VIO":
            self.dist += float(np.linalg.norm(self.vel[:2])) * dt
            self.t_vio += dt
            # Retain conservative empirical growth until sensor uncertainty is
            # fully represented/calibrated on the target vehicle.
            empirical_sigma = math.sqrt(
                1.0 + (self.k_dist * self.dist) ** 2
                + (self.k_bias * self.t_vio ** 1.5) ** 2
            )
            self.sigma = max(self.sigma, empirical_sigma)
            self.good_s = self.good_s + dt if gps_measurement_good else 0.0
            if (
                gps_measurement_good and self.good_s >= self.reacq_s
                and np.linalg.norm(gps["pos"][:2] - self.pos[:2])
                < 3.0 * self.sigma + self.mon.gate
            ):
                self.offset = _finite_vector("gps.pos", gps["pos"], 3) - self.pos
                self.state = "BLEND"
                self.blend_left = max(
                    self.blend_s,
                    float(np.linalg.norm(self.offset)) / self.max_reacq_correction_mps,
                )
                self.blend_total = self.blend_left
                self.events.append((round(self.t, 2), "VIO->GPS blend"))

        if self.state == "BLEND":
            fraction = min(dt / max(self.blend_left, dt), 1.0)
            step = self.offset * fraction
            self.max_corr = max(self.max_corr, float(np.linalg.norm(step)) / dt)
            self.x[_POS] += step
            self.offset -= step
            self.blend_left -= dt
            self._sync_public_state()
            if self.blend_left <= 1e-3:
                self.state = "GPS"
                self.good_s = 0.0
                self.dist = 0.0
                self.t_vio = 0.0
                self.events.append((round(self.t, 2), "GPS restored"))

        action = (
            "CONTINUE" if self.sigma < 0.5 * self.sigma_max
            else "SLOW_AND_ALERT" if self.sigma < self.sigma_max
            else "LOITER_RTL"
        )
        return self.pos.copy(), self.vel.copy(), self.state, float(self.sigma), action

    @property
    def wind_ned(self):
        """Current horizontal wind estimate in N/E axes (m/s)."""
        return self.x[9:11].copy()
