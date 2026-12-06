import unittest
from types import SimpleNamespace

import numpy as np
from scipy import signal

import sixdof


def make_config(safety=None, span=12.0):
    return sixdof.SixDOFConfig(
        mass_kg=32.0,
        wing_area_m2=span ** 2 / 18.0,
        span_m=span,
        mean_chord_m=span / 18.0,
        inertia_kg_m2=((65.0, 0.0, 0.0), (0.0, 45.0, 0.0), (0.0, 0.0, 100.0)),
        safety=safety or sixdof.SafetyEnvelope(),
    )


class SixDOFTests(unittest.TestCase):
    def test_nonlinear_rhs_is_finite_and_uses_ned_gravity(self):
        config = make_config()
        state = np.array([0, 0, 0, 20, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=float)
        derivative = sixdof.sixdof_rhs(0.0, state, sixdof.ControlInputs(), config)

        self.assertEqual(derivative.shape, (13,))
        self.assertTrue(np.all(np.isfinite(derivative)))
        np.testing.assert_allclose(derivative[:3], [20.0, 0.0, 0.0])
        self.assertGreater(derivative[5], 9.0)
        self.assertLess(derivative[3], 0.0)

    def test_polar_responds_to_reynolds_number(self):
        config = make_config()
        low_re = sixdof.reynolds_dependent_polar(config, 0.05, 0.0, 5.0)
        high_re = sixdof.reynolds_dependent_polar(config, 0.05, 0.0, 25.0)

        self.assertLess(low_re.reynolds_number, high_re.reynolds_number)
        self.assertGreater(low_re.cd, high_re.cd)
        self.assertGreater(low_re.cl, 0.0)

    def test_safety_envelope_fails_closed_and_detects_limits(self):
        safety = sixdof.SafetyEnvelope(500.0, 200.0, 20.0, 0.8)
        config = make_config(safety)
        passed = sixdof.evaluate_safety_envelope(config, 10.0, 100.0, 100.0)
        self.assertTrue(passed["within_limits"])
        sixdof.assert_within_safety_envelope(config, passed)

        failed = sixdof.evaluate_safety_envelope(config, 17.0, 600.0, 1000.0)
        self.assertEqual(set(failed["violations"]), {
            "dynamic_pressure", "root_bending", "flutter_speed"
        })
        with self.assertRaises(RuntimeError):
            sixdof.assert_within_safety_envelope(config, failed)
        with self.assertRaises(ValueError):
            sixdof.assert_within_safety_envelope(make_config(), passed)

    def test_dryden_generator_is_seed_reproducible_and_spectra_are_finite(self):
        first = sixdof.DrydenGust(12.0, 9.0, rng=np.random.default_rng(42))
        second = sixdof.DrydenGust(12.0, 9.0, rng=np.random.default_rng(42))
        for _ in range(20):
            np.testing.assert_allclose(first.step(0.02), second.step(0.02))

        omega, *spectra, sigmas = sixdof.von_karman(9.0, 12.0)
        self.assertTrue(np.all(np.diff(omega) > 0.0))
        self.assertTrue(all(np.all(np.isfinite(psd)) and np.all(psd >= 0.0) for psd in spectra))
        self.assertEqual(len(sigmas), 3)

    def test_legacy_linear_model_remains_available(self):
        aircraft = SimpleNamespace(
            mass=32.0,
            S=8.0,
            span=12.0,
            AR=18.0,
            CD0=0.016,
            k=1.0 / (np.pi * 0.85 * 18.0),
        )
        result = sixdof.model(aircraft, 12.0)
        self.assertEqual(result["A_lon"].shape, (4, 4))
        self.assertEqual(result["A_lat"].shape, (4, 4))
        self.assertTrue(np.all(np.isfinite(result["A_lon"])))
        self.assertGreater(result["q_pa"], 0.0)

    def test_invalid_quaternion_and_state_are_rejected(self):
        config = make_config()
        state = np.zeros(13)
        with self.assertRaises(ValueError):
            sixdof.sixdof_rhs(0.0, state, sixdof.ControlInputs(), config)
        with self.assertRaises(ValueError):
            sixdof.quaternion_to_dcm_body_to_ned((0.0, 0.0, 0.0, 0.0))

    def test_root_bending_scales_with_wingspan(self):
        moment_12 = sixdof.root_bending_moment(1000.0, 12.0)
        moment_15 = sixdof.root_bending_moment(1000.0, 15.0)
        self.assertAlmostEqual(moment_15 / moment_12, 15.0 / 12.0)

    def test_state_space_rms_uses_stable_resolvent_response(self):
        system = signal.StateSpace([[-2.0]], [[3.0]], [[4.0]], [[0.0]])
        omega = np.linspace(0.0, 20.0, 8001)
        actual = sixdof.rms(system, omega, np.ones_like(omega))
        expected = np.sqrt(72.0 * np.arctan(10.0))
        self.assertAlmostEqual(actual, expected, delta=0.01)


if __name__ == "__main__":
    unittest.main()
