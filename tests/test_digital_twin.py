import unittest

from blood_bank_ai.digital_twin import run_digital_twin_simulation


class DigitalTwinTests(unittest.TestCase):
    def test_digital_twin_three_strategies_and_conservation(self):
        res = run_digital_twin_simulation(
            scenario_name="Sudden Accident / Trauma Surge",
            demand_increase_pct=150,
            inventory_scale_pct=60,
            affected_hospitals=3,
            disruption_level="No disruption",
            duration_days=7,
            seed=42,
        )
        self.assertIn("comparison_df", res)
        self.assertEqual(len(res["comparison_df"]), 3)
        self.assertIn(res["best_strategy"], ["Baseline", "Forecast-Based", "Optimized Redistribution"])
        self.assertIn("Baseline", res["explanation"])

        for strat, sr in res["strategy_results"].items():
            self.assertGreater(sr["demand_generated"], 0)
            self.assertEqual(
                sr["requests_fulfilled"] + sr["unfulfilled_demand"],
                sr["demand_generated"],
                f"Conservation failed for {strat}",
            )
            self.assertGreaterEqual(sr["fulfilment_pct"], 0.0)
            self.assertLessEqual(sr["fulfilment_pct"], 100.0)
            self.assertEqual(len(sr["daily_df"]), 7)

    def test_transportation_disruption_impacts_transfers(self):
        no_dis = run_digital_twin_simulation(
            scenario_name="Uneven Inventory Distribution",
            demand_increase_pct=100,
            inventory_scale_pct=80,
            affected_hospitals=3,
            disruption_level="No disruption",
            duration_days=7,
            seed=99,
        )
        sev_dis = run_digital_twin_simulation(
            scenario_name="Uneven Inventory Distribution",
            demand_increase_pct=100,
            inventory_scale_pct=80,
            affected_hospitals=3,
            disruption_level="Severe disruption",
            duration_days=7,
            seed=99,
        )
        opt_no = no_dis["strategy_results"]["Optimized Redistribution"]
        opt_sev = sev_dis["strategy_results"]["Optimized Redistribution"]
        self.assertGreaterEqual(opt_no["units_transferred"], opt_sev["units_transferred"])


if __name__ == "__main__":
    unittest.main()
