"""Headless civilian pipeline simulation and optional local PX4 Offboard bench."""

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from mode_b import tdlas
from swarmos_flight.mission_arbiter import MissionArbiter, MissionState
from swarmos_flight.nav_fallback import GpsMonitor, synthetic_nav_sample
from swarmos_flight.pnr_calculator import point_of_no_return
from swarmos_flight.px4_interface import (
    MAX_DEFAULT_SITL_INSTANCES,
    MockVehicle,
    SITL_SETPOINT_HZ,
    run_px4_sitl_bench,
)


# The repository's code directory shares a name with a standard-library module.
sys.path.insert(0, str(ROOT / "code"))
try:
    from dag_ledger import DAGLedger
    from sixdof import DrydenGust
finally:
    sys.path.pop(0)


DT = 1.0 / SITL_SETPOINT_HZ
TICKS = 325
SCAN_TICKS = 25
LOSS_TICK = 190
LOW_BATTERY_TICK = 200
RECOVERY_TICK = 215
RESERVE_WH = 25.0
DOCK_NE = np.array([0.0, -20.0])
ACTIVE_SURVEY = (MissionState.SURVEY, MissionState.INSPECT)


def _propulsion_w(_airspeed):
    return 110.0


class PipelineFixture:
    """One aircraft in the seeded, flat-ground pipeline fixture."""

    def __init__(self, index, seed, leaks, scan_phase):
        altitude = 40.0 + index
        self.vehicle = MockVehicle(f"uav{index}", pos=(12.0 * index, 40.0, -altitude), seed=seed)
        self.gust = DrydenGust(12.0, 2.0, altitude, rng=np.random.default_rng(seed))
        self.gust.step(DT)
        self.laser = tdlas.TdlasLaser(seed=seed, spike_rate_per_h=0.0, interferent_rate_per_h=0.0)
        self.detector = tdlas.Detector(rate=self.laser.rate)
        self.monitor = GpsMonitor()
        self.arbiter = MissionArbiter()
        self.leaks = leaks
        self.scan_phase = scan_phase
        self.pending = None
        self.plume_detected = False
        self.energy_wh = 26.0
        self.index = index

    def step(self, tick):
        timestamp = tick * DT
        vehicle = self.vehicle
        # The mock uses a local wind velocity in its kinematics and sensor model.
        mean_wind = 2.0 + 0.05 * (-vehicle.p[2] - 40.0)
        along, across, down = self.gust.step(DT)
        wind = np.array([-across, mean_wind + along, down])
        vehicle.wind_ned = wind[:2]

        gps = vehicle.gps()
        if self.index == 0 and LOSS_TICK <= tick < RECOVERY_TICK:
            gps, _ = synthetic_nav_sample(gps, 0.0, gps_loss=True)
        navigation_valid = self.monitor.update(gps, predicted=None, sigma=0.0)
        self.energy_wh = max(RESERVE_WH, self.energy_wh - 131.0 * DT / 3600.0)
        if self.index == 0 and tick == LOW_BATTERY_TICK:
            self.energy_wh = RESERVE_WH
        pnr = point_of_no_return(
            self.energy_wh, RESERVE_WH, vehicle.p[:2], vehicle.v[:2], DOCK_NE, wind[:2],
            _propulsion_w, 12.0, 21.0, 131.0, horizon_s=DT, dt=DT,
        )

        # A batch becomes visible to the detector after its acquisition interval.
        was_surveying = self.arbiter.state in ACTIVE_SURVEY
        surveying = navigation_valid and tick >= 5 and not pnr["must_turn_now"]
        if not surveying or not was_surveying:
            self.pending = None
            self.detector.fires.clear()
            self.plume_detected = False
        if surveying and tick % SCAN_TICKS == self.scan_phase:
            if self.pending is not None:
                self.plume_detected = self.detector.update(*self.pending)
            wind_speed = float(np.linalg.norm(wind[:2]))
            wind_to = math.atan2(wind[0], wind[1])
            scan = self.laser.sample(
                timestamp, vehicle.p[[1, 0]], -vehicle.p[2], np.array([1.0, 0.0]), self.leaks,
                wind_speed, wind_to, n=int(self.laser.rate * SCAN_TICKS * DT),
            )
            self.pending = timestamp, scan

        previous = self.arbiter.state
        state = self.arbiter.update(
            survey_requested=tick >= 5, navigation_valid=navigation_valid,
            return_required=pnr["must_turn_now"], plume_detected=self.plume_detected,
        )
        command = np.zeros(3)
        if state == MissionState.SURVEY:
            command[1] = 4.0
        elif state == MissionState.INSPECT:
            command[1] = 1.0
        elif state == MissionState.RETURN:
            to_dock = DOCK_NE - vehicle.p[:2]
            command[:2] = to_dock / max(np.linalg.norm(to_dock) / 3.0, 1.0)
        vehicle.set_velocity_ned(*(command + wind))
        vehicle.advance(DT)

        transition = None
        if state != previous:
            margin = pnr["margin_wh_now"]
            transition = {
                "vehicle": vehicle.name, "tick": tick, "time_s": timestamp,
                "from": previous.value, "to": state.value, "navigation_valid": navigation_valid,
                "return_margin_wh": margin if math.isfinite(margin) else None,
            }
        return transition, wind


def _pipeline_run(vehicle_count, seed, *, leak_present):
    leaks = [tdlas.Leak((0.0, 0.0), rate_kg_s=0.05)] if leak_present else []
    # Keep the flight ticks aligned while distributing independent sensor acquisition work.
    fleet = [PipelineFixture(index, seed + index, leaks, index * SCAN_TICKS // vehicle_count)
             for index in range(vehicle_count)]
    ledger = DAGLedger("pipeline_fixture")
    transitions = []
    digest = hashlib.sha256()
    max_tick_ms = 0.0
    min_agl_m = math.inf
    max_agl_m = -math.inf
    for tick in range(TICKS):
        started = time.perf_counter()
        for fixture in fleet:
            transition, wind = fixture.step(tick)
            digest.update(np.asarray([fixture.vehicle.p, fixture.vehicle.v, wind], dtype="<f8").tobytes())
            altitude = float(-fixture.vehicle.p[2])
            min_agl_m = min(min_agl_m, altitude)
            max_agl_m = max(max_agl_m, altitude)
            if transition is not None:
                entry = ledger.add(tick, json.dumps(transition, sort_keys=True, allow_nan=False))
                transitions.append({**transition, "ledger_id": entry})
                digest.update(entry.encode("ascii"))
        max_tick_ms = max(max_tick_ms, 1000.0 * (time.perf_counter() - started))
    return {
        "trace_sha256": digest.hexdigest(), "transitions": transitions,
        "min_agl_m": min_agl_m, "max_agl_m": max_agl_m, "max_tick_work_ms": max_tick_ms,
    }, ledger


def _ledger_check(source):
    records = list(source.recs.values())
    peer = DAGLedger("verification_peer")
    rid, parents, payload, origin, tick = records[-1]
    orphan = peer.merge([records[-1]])
    tampered = peer.merge([(rid, parents, payload + " changed", origin, tick)])
    replay = peer.merge(reversed(records))
    return {
        "passed": orphan == (0, 0, 1) and tampered == (0, 1, 0)
        and replay == (len(records), 0, 0) and peer.recs == source.recs,
        "records": len(records), "orphans_observed": orphan[2], "tampered_rejected": tampered[1],
    }


def _synthetic_fault_checks():
    position = np.zeros(3)
    gps = {"fix": 3, "sats": 14, "hdop": 0.8, "pos": position.copy()}
    lost, _ = synthetic_nav_sample(gps, 0.0, gps_loss=True)
    abrupt_loss = not GpsMonitor().update(lost, position, 1.0)
    monitor = GpsMonitor()
    first_rejected = None
    for index in range(81):
        drift = 0.5 * index
        sample, _ = synthetic_nav_sample(gps, 0.0, position_offset_ned_m=(drift, 0.0, 0.0))
        if not monitor.update(sample, position, 1.0):
            first_rejected = drift
            break
    _, biased_heading = synthetic_nav_sample(gps, math.radians(175.0), compass_bias_rad=math.radians(20.0))
    return {
        "gps_loss_rejected": abrupt_loss,
        "gps_drift_first_rejected_m": first_rejected,
        "gps_drift_rejected": first_rejected is not None and 18.0 < first_rejected <= 20.0,
        "compass_bias_wrapped": math.isclose(math.degrees(biased_heading), -165.0),
        "original_gps_unchanged": gps["fix"] == 3 and bool(np.array_equal(gps["pos"], position)),
    }


def run_mock_suite(vehicle_count, seed):
    first, ledger = _pipeline_run(vehicle_count, seed, leak_present=True)
    repeat, _ = _pipeline_run(vehicle_count, seed, leak_present=True)
    clean, _ = _pipeline_run(vehicle_count, seed, leak_present=False)
    primary = [event for event in first["transitions"] if event["vehicle"] == "uav0"]
    hold = [event for event in primary if event["to"] == "hold"]
    returns = [event for event in primary if event["to"] == "return"]
    faults = _synthetic_fault_checks()
    ledger_result = _ledger_check(ledger)
    max_tick_ms = max(run["max_tick_work_ms"] for run in (first, repeat, clean))
    checks = {
        "seeded_replay": first["trace_sha256"] == repeat["trace_sha256"],
        "loop_work_under_20_ms": max_tick_ms < 1000.0 * DT,
        "inspection_altitude": all(30.0 <= run["min_agl_m"] <= run["max_agl_m"] <= 80.0
                                   for run in (first, repeat, clean)),
        "pipeline_leak_detected": any(event["to"] == "inspect" and event["tick"] < LOSS_TICK
                                      for event in primary),
        "leak_free_control": all(event["to"] != "inspect" for event in clean["transitions"]),
        "gps_loss_hold": [event["tick"] for event in hold] == [LOSS_TICK],
        "battery_return_after_recovery": len(returns) == 1 and returns[0]["tick"] == RECOVERY_TICK
        and returns[0]["return_margin_wh"] is not None and returns[0]["return_margin_wh"] < 0.0
        and primary[-1] == returns[0],
        "synthetic_sensor_faults": all(faults[key] for key in (
            "gps_loss_rejected", "gps_drift_rejected", "compass_bias_wrapped", "original_gps_unchanged",
        )),
        "ledger_tamper_rejected": ledger_result["passed"],
    }
    return {
        "passed": all(checks.values()), "checks": checks, "physics_step_s": DT, "ticks_per_run": TICKS,
        "max_tick_work_ms": max_tick_ms, "sensor_faults": faults, "ledger": ledger_result,
        "with_leak": first, "without_leak": clean, "replay_sha256": repeat["trace_sha256"],
    }


def _write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "px4"), default="mock")
    parser.add_argument("--vehicles", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "sitl_validation_report.json")
    args = parser.parse_args(argv)
    if not 1 <= args.vehicles <= MAX_DEFAULT_SITL_INSTANCES or args.seed < 0:
        parser.error(f"--vehicles must be in 1..{MAX_DEFAULT_SITL_INSTANCES} and --seed must be non-negative")

    try:
        mock = run_mock_suite(args.vehicles, args.seed)
    except Exception as error:
        mock = {"passed": False, "error": f"{type(error).__name__}: {error}"}

    px4 = {"status": "not_run", "passed": None}
    if args.backend == "px4":
        try:
            px4 = asyncio.run(run_px4_sitl_bench(args.vehicles))
            px4["status"] = "passed" if px4["passed"] else "failed"
        except ImportError as error:
            px4 = {"status": "unavailable", "passed": False, "error": str(error)}
        except Exception as error:
            px4 = {"status": "failed", "passed": False, "error": f"{type(error).__name__}: {error}"}

    passed = mock["passed"] and (args.backend == "mock" or px4["passed"])
    report = {
        "schema_version": 1, "backend_requested": args.backend, "passed": bool(passed),
        "vehicles": args.vehicles, "seed": args.seed, "mock_pipeline": mock, "px4_offboard": px4,
    }
    _write_report(args.output, report)
    print(f"{'PASS' if passed else 'FAIL'} {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
