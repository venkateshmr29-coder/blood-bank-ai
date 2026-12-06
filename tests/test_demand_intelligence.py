import unittest
import pandas as pd

from blood_bank_ai.data import generate_sample_hospital_requests, load_huggingface_facility_data
from blood_bank_ai.demand_intelligence import (
    BLOOD_GROUPS,
    DI_FEATURE_COLUMNS,
    build_demand_features,
    classify_shortage_risk_4tier,
    compute_network_demand_intelligence,
    forecast_group_demand_intelligence,
)


class DemandIntelligenceTests(unittest.TestCase):
    def test_feature_engineering_is_leak_free(self):
        df = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-01", periods=30, freq="D"),
                "demand_units": list(range(1, 31)),
            }
        )
        feats = build_demand_features(df)
        self.assertTrue(set(DI_FEATURE_COLUMNS).issubset(feats.columns))
        # Row 0 corresponds to index 14 (value 15), so lag_1 must be 14 and lag_14 must be 1
        self.assertEqual(feats.loc[0, "lag_1"], 14.0)
        self.assertEqual(feats.loc[0, "lag_14"], 1.0)

    def test_ml_forecast_and_baseline_comparison(self):
        df = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-01", periods=75, freq="D"),
                "demand_units": [10 + (i % 7) * 2 for i in range(75)],
            }
        )
        res = forecast_group_demand_intelligence(
            group_df=df,
            blood_group="A+",
            available_units=80,
            low_stock_threshold=20,
            expiring_soon=2,
        )
        self.assertTrue(res["is_ml_model"])
        self.assertIsNotNone(res["ml_mae"])
        self.assertIsNotNone(res["baseline_mae"])
        self.assertGreater(res["pred_7d"], 0)
        self.assertGreaterEqual(res["pred_14d"], res["pred_7d"])
        self.assertGreaterEqual(res["pred_30d"], res["pred_14d"])
        self.assertEqual(len(res["forecast_30d_df"]), 30)

    def test_insufficient_data_uses_transparent_rule_based_fallback(self):
        short_df = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-01", periods=10, freq="D"),
                "demand_units": [5] * 10,
            }
        )
        res = forecast_group_demand_intelligence(
            group_df=short_df,
            blood_group="O-",
            available_units=20,
            low_stock_threshold=10,
        )
        self.assertFalse(res["is_ml_model"])
        self.assertEqual(res["method_used"], "Rule-Based Fallback")
        self.assertIsNone(res["ml_mae"])
        self.assertIsNone(res["ml_rmse"])
        self.assertEqual(res["pred_7d"], 35)
        self.assertEqual(res["pred_14d"], 70)
        self.assertEqual(res["pred_30d"], 150)

    def test_four_tier_shortage_risk_classification(self):
        crit = classify_shortage_risk_4tier(
            available_units=10, low_stock_threshold=15, expiring_soon=0,
            pred_7d=40, pred_14d=80, pred_30d=170,
        )
        self.assertEqual(crit["risk_level"], "Critical Risk")

        high = classify_shortage_risk_4tier(
            available_units=32, low_stock_threshold=20, expiring_soon=0,
            pred_7d=40, pred_14d=80, pred_30d=170,
        )
        self.assertEqual(high["risk_level"], "High Risk")

        med = classify_shortage_risk_4tier(
            available_units=60, low_stock_threshold=20, expiring_soon=0,
            pred_7d=40, pred_14d=80, pred_30d=170,
        )
        self.assertEqual(med["risk_level"], "Medium Risk")

        low = classify_shortage_risk_4tier(
            available_units=120, low_stock_threshold=20, expiring_soon=0,
            pred_7d=40, pred_14d=80, pred_30d=170,
        )
        self.assertEqual(low["risk_level"], "Low Risk")

    def test_network_demand_intelligence_all_eight_groups(self):
        ddf, idf = load_huggingface_facility_data("District Hospital")
        reqs = generate_sample_hospital_requests()
        di = compute_network_demand_intelligence(ddf, idf, reqs)
        self.assertEqual(len(di["summary_df"]), 8)
        self.assertEqual(set(di["summary_df"]["Blood Group"]), set(BLOOD_GROUPS))
        self.assertIn("Risk Explanation", di["summary_df"].columns)
        self.assertTrue(
            set(di["summary_df"]["Risk Tier"]).issubset({"Low Risk", "Medium Risk", "High Risk", "Critical Risk"})
        )


if __name__ == "__main__":
    unittest.main()
