"""NED vehicle interfaces for deterministic simulation and PX4 via MAVSDK.

MAVSDK owns PX4/MAVLink framing and sends the autopilot heartbeat. This wrapper
monitors connection health and offboard-setpoint freshness, applies an explicit
watchdog action, and can write timestamped JSON-lines telemetry.
"""

import asyncio
from contextlib import aclosing
import json
import math
import time

import numpy as np


def _finite_vector(name, values, size):
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError("{} must be a finite vector of shape ({},)".format(name, size))
    return result


class MockVehicle:
    """Seeded NED point-mass vehicle with GNSS, barometer and flow-like sensors."""

    def __init__(
        self, name="uav0", pos=(0.0, 0.0, 0.0), seed=0, tau=0.5, gust=0.15,
        watchdog_timeout_s=1.0,
    ):
        if not math.isfinite(tau) or tau <= 0.0 or not math.isfinite(gust) or gust < 0.0:
            raise ValueError("tau must be positive and gust non-negative")
        if not math.isfinite(watchdog_timeout_s) or watchdog_timeout_s <= 0.0:
            raise ValueError("watchdog_timeout_s must be finite and positive")
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.p = _finite_vector("pos", pos, 3)
        self.v = np.zeros(3)
        self.sp = np.zeros(3)
        self.tau = float(tau)
        self.gust = float(gust)
        self.t = 0.0
        self.gps_blocked = False
        self.gps_spoof = np.zeros(3)
        self.alive = True
        self.landed = False
        self.flow_bias = np.zeros(2)
        self.flow_ok = True
        self.wind_ned = np.zeros(2)
        self._accel = np.zeros(3)
        self.watchdog_timeout_s = float(watchdog_timeout_s)
        self.last_setpoint_s = 0.0
        self.heartbeat_period_s = 1.0
        self.last_heartbeat_s = 0.0
        self.watchdog_action = "NOMINAL"
        self.telemetry = []

    def set_velocity_ned(self, vn, ve, vd):
        self.sp = _finite_vector("velocity setpoint", (vn, ve, vd), 3)
        self.last_setpoint_s = self.t
        self.watchdog_action = "NOMINAL"

    def advance(self, dt):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if not self.alive or self.landed:
            self.v[:] = 0.0
            self._accel[:] = 0.0
            return
        if self.t - self.last_setpoint_s > self.watchdog_timeout_s:
            self.sp[:] = 0.0
            self.watchdog_action = "WATCHDOG_HOLD"
        old_velocity = self.v.copy()
        self.v += (self.sp - self.v) / self.tau * dt
        self.v += self.rng.normal(0.0, self.gust, 3) * math.sqrt(dt)
        self._accel = (self.v - old_velocity) / dt
        self.p += self.v * dt
        self.t += dt
        self.flow_bias += self.rng.normal(0.0, 0.02, 2) * math.sqrt(dt)
        if self.t - self.last_heartbeat_s >= self.heartbeat_period_s:
            self.last_heartbeat_s = self.t

    def gps(self):
        if self.gps_blocked:
            return dict(fix=0, sats=0, hdop=99.0, pos=None)
        return dict(fix=3, sats=14, hdop=0.8,
                    pos=self.p + self.gps_spoof + self.rng.normal(0.0, 0.8, 3))

    def flow_velocity(self):
        if not self.flow_ok:
            return None
        return self.v[:2] + self.flow_bias + self.rng.normal(0.0, 0.05, 2)

    def baro_alt(self):
        return -self.p[2] + self.rng.normal(0.0, 0.3)

    def imu_accel_ned(self):
        return self._accel + self.rng.normal(0.0, 0.03, 3)

    def magnetometer_heading_rad(self):
        air_velocity = self.v[:2] - self.wind_ned
        horizontal_speed = np.linalg.norm(air_velocity)
        if horizontal_speed < 1e-3:
            return 0.0
        return float(math.atan2(air_velocity[1], air_velocity[0]) + self.rng.normal(0.0, math.radians(1.0)))

    def airspeed_mps(self):
        return float(max(
            np.linalg.norm(self.v[:2] - self.wind_ned) + self.rng.normal(0.0, 0.05),
            0.0,
        ))

    def sensor_snapshot(self):
        return {
            "timestamp_s": float(self.t),
            "position_ned_m": self.p.copy(),
            "velocity_ned_mps": self.v.copy(),
            "imu_accel_ned_mps2": self.imu_accel_ned(),
            "barometer_altitude_m": self.baro_alt(),
            "mag_heading_rad": self.magnetometer_heading_rad(),
            "optical_flow_velocity_ne_mps": self.flow_velocity(),
            "airspeed_mps": self.airspeed_mps(),
            "wind_ne_mps": self.wind_ned.copy(),
            "heartbeat_age_s": float(self.t - self.last_heartbeat_s),
            "watchdog_action": self.watchdog_action,
        }

    def position_truth(self):
        return self.p.copy()


class Px4MavsdkVehicle:
    """MAVSDK PX4 adapter with offboard watchdog and telemetry logging.

    The MAVSDK transport emits the MAVLink v2 ground-station heartbeat. Since
    MAVSDK's public API does not expose raw heartbeat frames, connection-state
    changes and telemetry freshness are monitored here; no heartbeat is forged.
    """

    def __init__(
        self,
        url="udp://:14540",
        watchdog_timeout_s=1.0,
        heartbeat_timeout_s=3.0,
        telemetry_log_path=None,
        watchdog_action="land",
        connection_timeout_s=30.0,
        sensor_providers=None,
    ):
        for name, value in (
            ("watchdog_timeout_s", watchdog_timeout_s),
            ("heartbeat_timeout_s", heartbeat_timeout_s),
            ("connection_timeout_s", connection_timeout_s),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("{} must be finite and positive".format(name))
        if watchdog_action not in ("land", "hold"):
            raise ValueError("watchdog_action must be 'land' or 'hold'")
        import asyncio
        from mavsdk import System
        from mavsdk.offboard import VelocityNedYaw

        self._a = asyncio
        self._V = VelocityNedYaw
        self.loop = asyncio.new_event_loop()
        self.sys = System()
        self.watchdog_timeout_s = float(watchdog_timeout_s)
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self.connection_timeout_s = float(connection_timeout_s)
        self.watchdog_action = watchdog_action
        self.telemetry_log_path = telemetry_log_path
        self.sensor_providers = dict(sensor_providers or {})
        unknown_providers = set(self.sensor_providers) - {
            "optical_flow_velocity_ne_mps", "imu_accel_ned_mps2",
            "mag_heading_rad", "airspeed_mps", "wind_ne_mps",
        }
        if unknown_providers:
            raise ValueError("unsupported sensor providers: {}".format(sorted(unknown_providers)))
        self._pos = np.zeros(3)
        self._vel = np.zeros(3)
        self._gps = dict(fix=0, sats=0, hdop=float("inf"))
        self._baro_alt = float("nan")
        self._connected = False
        self._fault = None
        self._failsafe_sent = False
        self._last_telemetry_monotonic = None
        self._last_heartbeat_monotonic = None
        self._last_setpoint_monotonic = None
        self._last_setpoint = np.zeros(3)
        self.events = []
        self.loop.run_until_complete(self._connect(url))

    async def _connect(self, url):
        await self.sys.connect(system_address=url)

        async def wait_connected():
            async for state in self.sys.core.connection_state():
                if state.is_connected:
                    return

        await self._a.wait_for(wait_connected(), timeout=self.connection_timeout_s)
        await self.sys.action.arm()
        await self.sys.action.takeoff()
        await self._a.sleep(8.0)
        await self.sys.offboard.set_velocity_ned(self._V(0.0, 0.0, 0.0, 0.0))
        try:
            await self.sys.offboard.start()
        except Exception:
            await self.sys.action.land()
            raise
        now = time.monotonic()
        self._connected = True
        self._last_heartbeat_monotonic = now
        self._last_telemetry_monotonic = now
        self._last_setpoint_monotonic = now
        self.events.append((now, "OFFBOARD_STARTED"))

    def _run(self, coroutine):
        if self.loop.is_closed():
            raise RuntimeError("PX4 event loop is closed")
        return self.loop.run_until_complete(coroutine)

    def _write_log(self, record):
        if self.telemetry_log_path is None:
            return
        with open(self.telemetry_log_path, "a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")

    async def _connection_sample(self):
        async for state in self.sys.core.connection_state():
            return bool(state.is_connected)
        return False

    async def _telemetry_sample(self):
        async for pv in self.sys.telemetry.position_velocity_ned():
            self._pos = np.array([
                pv.position.north_m, pv.position.east_m, pv.position.down_m
            ], dtype=float)
            self._vel = np.array([
                pv.velocity.north_m_s, pv.velocity.east_m_s, pv.velocity.down_m_s
            ], dtype=float)
            break
        async for gps in self.sys.telemetry.gps_info():
            self._gps = dict(
                fix=int(gps.fix_type.value),
                sats=int(gps.num_satellites),
                hdop=float(getattr(gps, "hdop", 1.0)),
            )
            break
        async for altitude in self.sys.telemetry.altitude():
            self._baro_alt = float(altitude.relative_altitude_m)
            break

    def _trigger_failsafe(self, reason):
        if self._failsafe_sent:
            return
        self._fault = reason
        self.events.append((time.monotonic(), "WATCHDOG_" + reason.upper()))
        if self.watchdog_action == "land":
            self._run(self.sys.action.land())
        else:
            self._run(self.sys.action.hold())
        self._failsafe_sent = True

    def _check_watchdogs(self):
        now = time.monotonic()
        if self._last_heartbeat_monotonic is None or (
            now - self._last_heartbeat_monotonic > self.heartbeat_timeout_s
        ):
            self._trigger_failsafe("heartbeat_timeout")
            return
        if self._last_setpoint_monotonic is not None and (
            now - self._last_setpoint_monotonic > self.watchdog_timeout_s
        ):
            self._trigger_failsafe("setpoint_timeout")

    def set_velocity_ned(self, vn, ve, vd):
        velocity = _finite_vector("velocity setpoint", (vn, ve, vd), 3)
        self._check_watchdogs()
        if self._failsafe_sent:
            raise RuntimeError("PX4 watchdog has latched a failsafe: {}".format(self._fault))
        self._run(self.sys.offboard.set_velocity_ned(
            self._V(float(velocity[0]), float(velocity[1]), float(velocity[2]), 0.0)
        ))
        self._last_setpoint = velocity
        self._last_setpoint_monotonic = time.monotonic()

    def poll(self):
        try:
            self._connected = self._run(self._a.wait_for(
                self._connection_sample(), timeout=self.heartbeat_timeout_s
            ))
        except self._a.TimeoutError:
            self._connected = False
        now = time.monotonic()
        if self._connected:
            self._last_heartbeat_monotonic = now
        else:
            self._trigger_failsafe("connection_lost")
        try:
            self._run(self._a.wait_for(
                self._telemetry_sample(), timeout=self.heartbeat_timeout_s
            ))
            self._last_telemetry_monotonic = time.monotonic()
        except self._a.TimeoutError:
            self._trigger_failsafe("telemetry_timeout")
        self._check_watchdogs()
        record = {
            "timestamp_monotonic_s": self._last_telemetry_monotonic,
            "connected": self._connected,
            "position_ned_m": self._pos.tolist(),
            "velocity_ned_mps": self._vel.tolist(),
            "gps": {
                "fix": self._gps["fix"],
                "sats": self._gps["sats"],
                "hdop": self._gps["hdop"] if math.isfinite(self._gps["hdop"]) else None,
            },
            "barometer_altitude_m": self._baro_alt if math.isfinite(self._baro_alt) else None,
            "setpoint_ned_mps": self._last_setpoint.tolist(),
            "failsafe": self._fault,
        }
        self._write_log(record)
        return record

    def gps(self):
        self.poll()
        valid = self._gps["fix"] >= 3 and self._gps["sats"] > 0
        return dict(
            fix=self._gps["fix"] if valid else 0,
            sats=self._gps["sats"],
            hdop=self._gps["hdop"],
            pos=self._pos.copy() if valid else None,
        )

    def flow_velocity(self):
        self.poll()
        # MAVSDK local NED velocity is returned for SITL compatibility. It is
        # not claimed to be an independent optical-flow measurement.
        return self._vel[:2].copy()

    def baro_alt(self):
        self.poll()
        return self._baro_alt

    def sensor_snapshot(self):
        self.poll()
        def sample(name, size=None):
            provider = self.sensor_providers.get(name)
            if provider is None:
                return None
            value = provider()
            if value is None:
                return None
            if size is None:
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError("{} provider returned a non-finite value".format(name))
                return value
            return _finite_vector(name, value, size)

        heartbeat_age = (
            None if self._last_heartbeat_monotonic is None
            else time.monotonic() - self._last_heartbeat_monotonic
        )
        return {
            "timestamp_monotonic_s": self._last_telemetry_monotonic,
            "position_ned_m": self._pos.copy(),
            "velocity_ned_mps": self._vel.copy(),
            "barometer_altitude_m": self._baro_alt,
            "gps": dict(self._gps),
            "optical_flow_velocity_ne_mps": sample("optical_flow_velocity_ne_mps", 2),
            "imu_accel_ned_mps2": sample("imu_accel_ned_mps2", 3),
            "mag_heading_rad": sample("mag_heading_rad"),
            "airspeed_mps": sample("airspeed_mps"),
            "wind_ne_mps": sample("wind_ne_mps", 2),
            "heartbeat_age_s": heartbeat_age,
            "watchdog_action": self._fault or "NOMINAL",
        }

    def advance(self, dt):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        self.poll()

    def close(self):
        if not self.loop.is_closed():
            self.loop.close()


SITL_SETPOINT_HZ = 50
MAX_DEFAULT_SITL_INSTANCES = 10


def sitl_udp_ports(vehicle_count):
    """Use the distinct UDP ports allocated by default PX4 SITL startup."""
    if not 1 <= vehicle_count <= MAX_DEFAULT_SITL_INSTANCES:
        raise ValueError("default PX4 SITL ports support 1 to 10 vehicles")
    return list(range(14540, 14540 + vehicle_count))


async def _sitl_sample(stream, matches):
    async with aclosing(stream):
        async for sample in stream:
            if matches(sample):
                return sample
    raise RuntimeError("PX4 telemetry stream ended")


async def _sitl_batch(calls, timeout_s):
    results = await asyncio.wait_for(asyncio.gather(*calls, return_exceptions=True), timeout_s)
    for index, result in enumerate(results):
        if isinstance(result, BaseException):
            raise RuntimeError(f"instance {index}: {result}") from result
    return results


async def _connect_sitl_x500(system, port):
    try:
        await system.connect(system_address=f"udpin://127.0.0.1:{port}")
    except SystemExit as error:
        raise RuntimeError(f"MAVSDK server startup exited with code {error.code}") from error
    await _sitl_sample(system.core.connection_state(), lambda state: state.is_connected)
    model = await system.param.get_param_int("SYS_AUTOSTART")
    simulator = await system.param.get_param_int("SIM_GZ_EN")
    if model != 4001 or simulator != 1:
        raise RuntimeError("expected the Gazebo x500 PX4 SITL airframe")
    if await _sitl_sample(system.telemetry.armed(), lambda _: True):
        raise RuntimeError("expected a disarmed simulator instance")
    await _sitl_sample(
        system.telemetry.health(), lambda health: health.is_armable and health.is_local_position_ok
    )
    return await system.param.get_param_int("MAV_SYS_ID")


async def _takeoff_sitl_x500(system):
    await system.action.arm()
    await system.action.takeoff()
    await _sitl_sample(system.telemetry.in_air(), bool)
    await _sitl_sample(
        system.telemetry.position_velocity_ned(),
        lambda sample: sample.position.down_m < -1.0 and abs(sample.velocity.down_m_s) < 0.4,
    )
    heading = await _sitl_sample(system.telemetry.attitude_euler(), lambda _: True)
    return heading.yaw_deg


async def _land_sitl_x500(system):
    if await _sitl_sample(system.telemetry.armed(), lambda _: True):
        await system.action.land()
        await _sitl_sample(system.telemetry.armed(), lambda armed: not armed)


async def _stream_sitl_setpoints(operations, setpoints):
    """Issue one setpoint per vehicle per tick from a shared wall-clock schedule."""
    period_s = 1.0 / SITL_SETPOINT_HZ
    frames = 2 * SITL_SETPOINT_HZ
    clock = asyncio.get_running_loop().time
    due = clock()
    misses = 0
    longest_work_s = 0.0
    longest_cycle_s = 0.0
    for _ in range(frames):
        await asyncio.sleep(max(0.0, due - clock()))
        started = clock()
        await _sitl_batch((send(target) for send, target in zip(operations, setpoints)), 1.0)
        finished = clock()
        longest_work_s = max(longest_work_s, finished - started)
        longest_cycle_s = max(longest_cycle_s, finished - due)
        due += period_s
        if finished >= due:
            misses += 1
            due = finished + period_s
    return {
        "frames_per_vehicle": frames,
        "max_rpc_batch_ms": 1000 * longest_work_s,
        "max_cycle_completion_ms": 1000 * longest_cycle_s,
        "deadline_misses": misses,
    }


async def run_px4_sitl_bench(vehicle_count):
    """Run a short neutral-setpoint test on prestarted, local Gazebo x500 instances."""
    from mavsdk_grpc import System
    from mavsdk_grpc.offboard import Attitude, VelocityNedYaw
    from mavsdk_grpc.telemetry import FlightMode

    ports = sitl_udp_ports(vehicle_count)
    systems = [System(port=50051 + index) for index in range(vehicle_count)]
    report = {"udp_ports": ports, "setpoint_hz": SITL_SETPOINT_HZ, "phases": {}}
    stage = "connect"
    takeoff_attempted = False
    try:
        ids = await _sitl_batch(
            (_connect_sitl_x500(system, port) for system, port in zip(systems, ports)), 45.0
        )
        report["system_ids"] = ids
        if len(set(ids)) != len(ports):
            raise RuntimeError("the connected instances must have distinct MAVLink system IDs")
        stage = "read_hover_thrust"
        thrusts = await _sitl_batch(
            (system.param.get_param_float("MPC_THR_HOVER") for system in systems), 5.0
        )
        if not all(0.0 < thrust < 1.0 for thrust in thrusts):
            raise RuntimeError("invalid configured hover thrust")
        stage = "takeoff"
        takeoff_attempted = True
        headings = await _sitl_batch((_takeoff_sitl_x500(system) for system in systems), 30.0)
        if not all(math.isfinite(heading) for heading in headings):
            raise RuntimeError("invalid heading from PX4")
        velocities = [VelocityNedYaw(0.0, 0.0, 0.0, heading) for heading in headings]
        attitudes = [Attitude(0.0, 0.0, heading, thrust) for heading, thrust in zip(headings, thrusts)]
        stage = "start_offboard"
        velocity_rpcs = [system.offboard.set_velocity_ned for system in systems]
        await _sitl_batch((send(target) for send, target in zip(velocity_rpcs, velocities)), 5.0)
        await asyncio.sleep(1.2)
        await _sitl_batch((system.offboard.start() for system in systems), 5.0)
        for stage, operations, setpoints in (
            ("velocity", velocity_rpcs, velocities),
            ("attitude", [system.offboard.set_attitude for system in systems], attitudes),
        ):
            phase = await _stream_sitl_setpoints(operations, setpoints)
            report["phases"][stage] = phase
            modes = await _sitl_batch(
                (_sitl_sample(system.telemetry.flight_mode(), lambda _: True) for system in systems), 3.0
            )
            phase["all_offboard"] = all(mode == FlightMode.OFFBOARD for mode in modes)
            if not phase["all_offboard"]:
                raise RuntimeError("at least one simulator exited Offboard")
    except Exception as error:
        report["error"] = f"{stage}: {type(error).__name__} {error}".strip()
    finally:
        if takeoff_attempted:
            try:
                await _sitl_batch((_land_sitl_x500(system) for system in systems), 35.0)
                report["all_disarmed"] = True
            except Exception as error:
                report["landing_error"] = f"{type(error).__name__} {error}".strip()
                report["all_disarmed"] = False
    report["passed"] = (
        report.get("all_disarmed", False)
        and "error" not in report and len(report["phases"]) == 2
        and all(phase["deadline_misses"] == 0 for phase in report["phases"].values())
    )
    return report
