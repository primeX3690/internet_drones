"""Replay seeded MockVehicle telemetry through the avionics analysis backends."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

import avionics_core_cpp as core
from swarmos_flight.deconflict import cpa
from swarmos_flight.pnr_calculator import return_energy_wh
from swarmos_flight.px4_interface import MockVehicle


ABS_TOLERANCE = 1e-5
P99_BUDGET_MS = 2.0
FIXTURE_RATE_HZ = 50
FRAME_COUNT = 1500


@dataclass(frozen=True)
class ReplayResult:
    samples: int
    max_errors: tuple
    freshness_disagreements: int
    p99_ms: float


def _recorded_frames():
    timeout_s = 0.06
    first = MockVehicle("pipeline-a", pos=(0.0, 0.0, -43.0), seed=42, watchdog_timeout_s=timeout_s)
    second = MockVehicle("pipeline-b", pos=(210.0, 18.0, -51.0), seed=43)
    home = (-1500.0, 200.0, 0.0)
    dt = 1.0 / FIXTURE_RATE_HZ
    for index in range(FRAME_COUNT):
        # Deliberately include gaps in the mock command log.
        if index % 13 < 7:
            first.set_velocity_ned(5.0, 0.3, -0.05)
        second.set_velocity_ned(-4.0, -0.2, 0.05)
        cpa_args = (first.p.copy(), first.v.copy(), second.p.copy(), second.v.copy(), 8.0)
        wind = (2.0 + math.sin(index * dt), -0.5, 0.15)
        energy_args = (first.p.copy(), home, wind, 12.0, 110.0, 20.0, 95.0 - index * 0.04, 20.0)
        setpoint_args = (first.sp.copy(), first.t - first.last_setpoint_s, timeout_s)
        first.advance(dt)
        second.advance(dt)
        yield cpa_args, energy_args, setpoint_args, first.watchdog_action == "NOMINAL"


def _absolute_error(observed, expected):
    if observed == expected:
        return 0.0
    if not math.isfinite(observed) or not math.isfinite(expected):
        return math.inf
    return abs(observed - expected)


def _replay():
    errors = [0.0] * 4
    disagreements = 0
    durations_ms = []
    for approach_args, energy_args, setpoint_args, expected_fresh in _recorded_frames():
        position, home, wind, airspeed, propulsion, hotel, remaining, reserve = energy_args
        expected_approach = cpa(*approach_args)
        expected_margin = remaining - reserve - return_energy_wh(
            position, home, wind, lambda _: propulsion, airspeed, hotel,
        )

        start = time.perf_counter_ns()
        approach = core.closest_approach(*approach_args)
        margin = core.energy_margin_wh(*energy_args)
        fresh = core.logged_setpoint_fresh(*setpoint_args)
        durations_ms.append((time.perf_counter_ns() - start) / 1e6)

        for index, (observed, expected) in enumerate(zip((*approach, margin), (*expected_approach, expected_margin))):
            errors[index] = max(errors[index], _absolute_error(observed, expected))
        disagreements += fresh != expected_fresh

    durations_ms.sort()
    p99_index = math.ceil(0.99 * len(durations_ms)) - 1
    return ReplayResult(len(durations_ms), tuple(errors), disagreements, durations_ms[p99_index])


class AvionicsCppEquivalence(unittest.TestCase):
    metrics = None

    @classmethod
    def setUpClass(cls):
        cls.metrics = _replay()

    def test_replay_agrees_with_python(self):
        for metric, error in zip(("CPA time", "CPA horizontal", "CPA vertical", "energy margin"),
                                 self.metrics.max_errors):
            with self.subTest(metric=metric):
                self.assertLess(error, ABS_TOLERANCE)
        self.assertEqual(self.metrics.freshness_disagreements, 0)

    def test_native_replay_p99(self):
        if core.backend() != "cpp":
            self.skipTest("pybind11 extension unavailable")
        self.assertLess(self.metrics.p99_ms, P99_BUDGET_MS)

    def _check_boundaries(self):
        zero = (0.0, 0.0, 0.0)
        other = (10.0, 4.0, -5.0)
        time_s, horizontal_m, vertical_m = core.closest_approach(zero, zero, other, zero)
        self.assertEqual(time_s, 0.0)
        self.assertAlmostEqual(horizontal_m, math.hypot(10.0, 4.0), places=12)
        self.assertEqual(vertical_m, 5.0)
        self.assertEqual(core.closest_approach(zero, zero, other, (-1.0, 0.0, 0.0), 2.0)[0], 2.0)
        self.assertEqual(core.closest_approach(zero, zero, other, (1.0, 0.0, 0.0))[0], 0.0)
        self.assertEqual(core.energy_margin_wh(zero, zero, zero, 12.0, 100.0, 20.0, 15.0, 20.0), -5.0)
        self.assertEqual(core.energy_margin_wh(other, zero, (30.0, 0.0, 0.0), 12.0, 100.0, 20.0, 30.0, 20.0),
                         -math.inf)
        self.assertTrue(core.logged_setpoint_fresh(zero, 1.0, 1.0))
        self.assertFalse(core.logged_setpoint_fresh(zero, math.nextafter(1.0, math.inf), 1.0))
        self.assertFalse(core.logged_setpoint_fresh(zero, -1.0, 1.0))
        self.assertFalse(core.logged_setpoint_fresh(zero, 0.0, 0.0))
        self.assertFalse(core.logged_setpoint_fresh((math.nan, 0.0, 0.0), 0.0, 1.0))
        self.assertFalse(core.logged_setpoint_fresh((0.0, 0.0), 0.0, 1.0))
        with self.assertRaises(ValueError):
            core.closest_approach(zero, zero, other, zero, -1.0)
        with self.assertRaises(ValueError):
            core.energy_margin_wh(zero, zero, zero, 0.0, 100.0, 20.0, 15.0, 20.0)

    def test_selected_backend_boundary_cases(self):
        self._check_boundaries()

    def test_python_fallback_boundary_cases(self):
        with patch.object(core, "_native", None):
            self.assertEqual(core.backend(), "python")
            self._check_boundaries()


def _report(metrics, result, require_native, native_check):
    mode = core.backend()
    passed = result.wasSuccessful() and (not require_native or mode == "cpp")
    native_output = "Native allocation check was not requested."
    if native_check is not None:
        try:
            check = subprocess.run([str(native_check.resolve())], capture_output=True, text=True, timeout=15)
            passed &= check.returncode == 0
            native_output = f"Exit status {check.returncode}. `{check.stdout.strip()}`"
        except (OSError, subprocess.TimeoutExpired) as error:
            passed = False
            native_output = f"Native allocation check failed to run. {error}"

    values = "Replay could not complete."
    if metrics is not None:
        error_time, error_horizontal, error_vertical, error_energy = metrics.max_errors
        values = f"""| Metric | Observed |
| --- | ---: |
| Replay frames | {metrics.samples} |
| Maximum CPA time error | {error_time:.6g} s |
| Maximum horizontal separation error | {error_horizontal:.6g} m |
| Maximum vertical separation error | {error_vertical:.6g} m |
| Maximum return-energy margin error | {error_energy:.6g} Wh |
| Freshness classification disagreements | {metrics.freshness_disagreements} |
| Replay analysis p99 | {metrics.p99_ms:.6f} ms |"""
    if mode == "cpp":
        backend_note = "C++ results were compared with the original Python functions."
    else:
        backend_note = "The Python fallback ran. Native extension equivalence and binding timing remain unverified."
    report = f"""# Avionics C++ verification

**{'PASS' if passed else 'FAIL'}** on {platform.system()} {platform.machine()} with Python {platform.python_version()}.
Backend `{mode}`. {backend_note}

The test replays {FIXTURE_RATE_HZ} Hz telemetry from two seeded `MockVehicle` instances. It compares closest approach, constant-wind return-energy margin, and logged velocity-setpoint freshness against the existing Python reference. Numeric errors must be below `{ABS_TOLERANCE:g}` in their respective units. The native replay p99 budget is strictly below `{P99_BUDGET_MS:g} ms` per frame and includes Python argument checks and the binding calls.

{values}

## Native allocation check

{native_output}

The standalone CTest executable counts ordinary C++ `new` and `new[]` calls while exercising the fixed-size kernels. Python and pybind11 can allocate when converting values at the binding boundary. Host p99 measurements cover replay execution. Live PX4 timing, flight commands, navigation fusion and RF routing are outside this report's scope.

## Reproduce

Run from the repository root with the Python interpreter you intend to use for replay.

```sh
python -m pip install "pybind11>=3"
cmake -S avionics_core_cpp -B avionics_core_cpp/.build -DCMAKE_BUILD_TYPE=Release
cmake --build avionics_core_cpp/.build --config Release
ctest --test-dir avionics_core_cpp/.build -C Release -V
cmake --install avionics_core_cpp/.build --config Release --prefix .
python tests/test_avionics_cpp_equiv.py --require-native
```

Add `--native-check` with the path to the built `avionics_native_check` executable to record its result in this report. Configure with `-DAVIONICS_BUILD_PYTHON=OFF` to run the standalone C++ checks without pybind11. The package uses the existing Python reference when the compiled extension is absent. [pybind11 build documentation](https://pybind11.readthedocs.io/en/stable/compiling.html).
"""
    (ROOT / "docs" / "AVIONICS_CPP_REPORT.md").write_text(report, encoding="utf-8")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-native", action="store_true", help="fail if the extension did not load")
    parser.add_argument("--native-check", type=Path, help="run the compiled CTest executable and record its result")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AvionicsCppEquivalence)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if _report(AvionicsCppEquivalence.metrics, result, args.require_native, args.native_check) else 1


if __name__ == "__main__":
    raise SystemExit(main())
