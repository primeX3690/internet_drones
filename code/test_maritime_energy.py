import unittest

import numpy as np

from energy_sim import MaritimeDerating, simulate_year
from siteconf import airframe
from thermal_check import run_thermal_check


class MaritimeEnergyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aircraft = airframe(12, 18, 14)

    def test_salt_fog_accumulates_and_increases_propulsion_energy(self):
        clean = simulate_year(
            self.aircraft, 9.5, 9.0, 2.2, soar=False,
            rng=np.random.default_rng(42), salt_fog_exposure=0.0,
        )
        salty = simulate_year(
            self.aircraft, 9.5, 9.0, 2.2, soar=False,
            rng=np.random.default_rng(42), salt_fog_exposure=1.0,
            maritime_derating=MaritimeDerating(salt_fog_rate_per_hour=0.001),
        )
        self.assertAlmostEqual(clean["salt_fog_index"][-1], 0.0)
        self.assertGreater(salty["salt_fog_index"][-1], 0.9)
        self.assertGreater(salty["load_wh_day"], clean["load_wh_day"])
        self.assertTrue(np.all(np.isfinite(salty["battery_voltage_v"])))
        self.assertTrue(np.all(np.isfinite(salty["motor_temp_c"])))
        self.assertTrue(np.all(salty["soc"] >= 0.15 - 1e-12))

    def test_battery_temperature_limit_sheds_unavailable_load(self):
        hot = simulate_year(
            self.aircraft, 9.5, 9.0, 2.2, soar=False,
            rng=np.random.default_rng(4), ambient_temp_c=60.0,
            salt_fog_exposure=0.0,
        )
        self.assertGreater(hot["outage_h"], 0)
        self.assertGreaterEqual(hot["unserved_energy_wh"], 0.0)
        self.assertTrue(np.all(np.isfinite(hot["battery_current_a"])))

    def test_thermal_case_has_no_credit_without_positive_net_climb(self):
        result = run_thermal_check(
            solar_hours=2.0, updraft_scenarios=(0.0,), duty_scenarios=(0.5,),
        )
        case = result["cases"][0]
        self.assertFalse(case["soaring_feasible"])
        self.assertEqual(case["effective_soaring_time_share"], 0.0)
        self.assertEqual(case["energy_saved_Wh_per_day"], 0.0)


if __name__ == "__main__":
    unittest.main()
