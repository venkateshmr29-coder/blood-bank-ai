"""
Comprehensive Integration, Consistency, Security/Validation, and Edge-Case Tests
for BloodGrid AI (Predict -> Optimize -> Simulate).
"""

from io import StringIO
import unittest
import pandas as pd

from blood_bank_ai.data import (
    load_demand_data,
    load_huggingface_facility_data,
    load_inventory_data,
    validate_and_load_demand_data,
    validate_and_load_inventory_data,
)
from blood_bank_ai.digital_twin import DIGITAL_TWIN_SCENARIOS, run_digital_twin_simulation
from blood_bank_ai.forecasting import (
    compute_key_group_forecasts,
    train_and_evaluate_detailed,
)
from blood_bank_ai.inventory import get_inventory_assumptions
from blood_bank_ai.pipeline import (
    build_core_forecast_state,
    evaluate_selected_group_models,
    get_horizon_snapshot,
)
from blood_bank_ai.redistribution import (
    apply_approved_transfer_to_state,
    build_demonstration_network_state,
    optimize_blood_redistribution,
)
from blood_bank_ai.report import generate_audit_report_markdown


class PipelineAndEdgeCaseTests(unittest.TestCase):
    def test_csv_validation_handles_dirty_inputs_and_reports_issues(self):
        dirty_csv = (
            "date,blood_group,demand_units\n"
            "2025-01-01,A+,10\n"
            "2025-01-01,A+,12\n"       # duplicate date+group
            "bad-date,B+,8\n"          # invalid date
            "2025-01-02,XYZ,7\n"       # invalid blood group
            "2025-01-02,O-,-5\n"       # negative demand
            "2025-01-04,A+,14\n"       # interval gap (2025-01-02, 03 missing)
            ",O+,6\n"                  # missing date
        )
        df, report = validate_and_load_demand_data(StringIO(dirty_csv))
        self.assertEqual(len(df), 2)
        self.assertEqual(report["duplicate_rows_removed"], 1)
        self.assertEqual(report["invalid_date_rows"], 2)
        self.assertEqual(report["invalid_blood_group_rows"], 1)
        self.assertEqual(report["negative_demand_rows"], 1)
        self.assertGreater(report["total_missing_interval_days"], 0)
        self.assertFalse(report["is_clean"])

    def test_inventory_validation_clamps_negatives_and_filters_bad_groups(self):
        inv_csv = (
            "blood_group,available_units,low_stock_threshold,units_expiring_soon\n"
            "A+,-5,10,2\n"
            "BAD,15,5,1\n"
            "O-,20,8,3\n"
        )
        idf, report = validate_and_load_inventory_data(StringIO(inv_csv))
        self.assertEqual(len(idf), 2)
        self.assertEqual(report["invalid_blood_group_rows"], 1)
        self.assertEqual(report["negative_values_clamped"], 1)
        self.assertEqual(int(idf.loc[idf["blood_group"] == "A+", "available_units"].iloc[0]), 0)

    def test_chronological_train_val_test_split_has_no_leakage(self):
        df = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-01", periods=90, freq="D"),
                "blood_group": ["A+"] * 90,
                "demand_units": [15 + (i % 7) * 2 for i in range(90)],
            }
        )
        res = train_and_evaluate_detailed(df)
        train_df, val_df, test_df = res["train"], res["val"], res["test"]
        self.assertGreater(len(train_df), 0)
        self.assertGreater(len(val_df), 0)
        self.assertGreater(len(test_df), 0)
        self.assertLess(train_df["date"].max(), val_df["date"].min())
        self.assertLess(val_df["date"].max(), test_df["date"].min())

        mdf = res["metrics_df"]
        self.assertIn("Train MAE", mdf.columns)
        self.assertIn("Train R²", mdf.columns)
        self.assertIn("MAE (units/day)", mdf.columns)
        self.assertIn("RMSE (units/day)", mdf.columns)
        self.assertIn("R² Score", mdf.columns)
        weights = res["metadata"]["ensemble_weights"]
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=3)

    def test_cross_module_forecast_and_net_balance_consistency(self):
        ddf, idf = load_huggingface_facility_data("District Hospital")
        core = build_core_forecast_state(
            demand_df=ddf,
            inventory_df=idf,
            selected_model="Weighted Ensemble (AI Stacking)",
            lead_time=2,
            service_level=0.95,
        )
        for horizon in (7, 14, 30):
            snap = get_horizon_snapshot(core, selected_blood_group="A+", forecast_horizon=horizon)
            # Active KPI forecast for A+ MUST match key_forecasts['A+']
            self.assertEqual(snap["active_forecast_sum"], snap["key_forecasts"]["A+"])
            # Projected Net Balance MUST equal Available Stock - Forecast Demand
            self.assertEqual(
                snap["active_net_balance"],
                snap["active_available_stock"] - snap["active_forecast_sum"],
            )
            if horizon == 7:
                self.assertEqual(
                    snap["active_forecast_sum"],
                    core["di_result"]["group_results"]["A+"]["pred_7d"],
                )
                key_fc = compute_key_group_forecasts(ddf, horizon=7, model_name="Weighted Ensemble (AI Stacking)")
                self.assertEqual(key_fc["A+"], snap["key_forecasts"]["A+"])

        # Audit report must reflect exact same A+ forecast & net balance
        snap7 = get_horizon_snapshot(core, selected_blood_group="A+", forecast_horizon=7)
        sel_eval = evaluate_selected_group_models(ddf, "A+")
        md = generate_audit_report_markdown(
            inventory_df=idf,
            demand_df=ddf,
            metrics_df=sel_eval["metrics_df"],
            key_forecasts=snap7["key_forecasts"],
            facility_name="District Hospital",
            horizon=7,
            active_model_name="Weighted Ensemble (AI Stacking)",
            group_horizon_forecasts=snap7["group_horizon_forecasts"],
        )
        self.assertIn(f"**A+:** `{snap7['key_forecasts']['A+']} units`", md)
        self.assertIn("Academic Notice", md)

    def test_synthetic_dataset_and_csv_export_roundtrip(self):
        syn_demand = load_demand_data()
        syn_inv = load_inventory_data()
        core = build_core_forecast_state(syn_demand, syn_inv)
        snap = get_horizon_snapshot(core, "O-", 14)
        self.assertEqual(len(snap["active_forecast_df"]), 14)
        # Roundtrip CSV export
        csv_text = snap["active_forecast_df"].to_csv(index=False)
        reloaded = pd.read_csv(StringIO(csv_text))
        self.assertEqual(len(reloaded), 14)

    def test_transfer_approval_updates_inventory_and_blocks_over_transfer(self):
        net_state = build_demonstration_network_state(include_demo_hospitals=True)
        opt = optimize_blood_redistribution(net_state, component="PRBC", min_viable_shelf_days=3)
        rec_df = opt["recommendations_df"]
        self.assertGreater(len(rec_df), 0)
        first = rec_df.iloc[0]

        src_h = first["Source Hospital"]
        dst_h = first["Destination Hospital"]
        src_bg = first["Source Group"]
        dst_bg = first["Needed Group"]
        qty = int(first["Recommended Units"])

        before_src = int(
            net_state["network_df"]
            .loc[(net_state["network_df"]["Hospital"] == src_h) & (net_state["network_df"]["Blood Group"] == src_bg), "Available Units"]
            .iloc[0]
        )
        before_dst = int(
            net_state["network_df"]
            .loc[(net_state["network_df"]["Hospital"] == dst_h) & (net_state["network_df"]["Blood Group"] == dst_bg), "Available Units"]
            .iloc[0]
        )

        updated = apply_approved_transfer_to_state(
            network_state=net_state,
            source_hospital=src_h,
            destination_hospital=dst_h,
            source_group=src_bg,
            needed_group=dst_bg,
            component=first["Component"],
            units=qty,
            min_viable_shelf_days=3,
        )
        after_src = int(
            updated["network_df"]
            .loc[(updated["network_df"]["Hospital"] == src_h) & (updated["network_df"]["Blood Group"] == src_bg), "Available Units"]
            .iloc[0]
        )
        after_dst = int(
            updated["network_df"]
            .loc[(updated["network_df"]["Hospital"] == dst_h) & (updated["network_df"]["Blood Group"] == dst_bg), "Available Units"]
            .iloc[0]
        )
        self.assertEqual(after_src, before_src - qty)
        self.assertEqual(after_dst, before_dst + qty)

        # Attempting a massive transfer exceeding reserve must raise ValueError
        with self.assertRaises(ValueError):
            apply_approved_transfer_to_state(
                network_state=updated,
                source_hospital=src_h,
                destination_hospital=dst_h,
                source_group=src_bg,
                needed_group=dst_bg,
                component="PRBC",
                units=99999,
            )

    def test_edge_cases_zero_inventory_short_series_and_unviable_shelf_life(self):
        # 1. Zero inventory across all 8 groups
        zero_inv = pd.DataFrame(
            [
                {"blood_group": bg, "available_units": 0, "low_stock_threshold": 10, "units_expiring_soon": 0}
                for bg in ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
            ]
        )
        short_dem = pd.DataFrame(
            {
                "date": pd.date_range("2025-02-01", periods=10, freq="D"),
                "blood_group": ["A+"] * 10,
                "demand_units": [5] * 10,
            }
        )
        core = build_core_forecast_state(short_dem, zero_inv)
        snap = get_horizon_snapshot(core, "A+", 7)
        self.assertEqual(snap["active_available_stock"], 0)
        self.assertEqual(snap["active_rop_risk"]["level"], "Critical")
        self.assertEqual(snap["active_ai_risk"]["risk_level"], "Critical Risk")

        # 2. Short series (< 30 rows) must NOT fabricate ML accuracy metrics
        sel_eval = evaluate_selected_group_models(short_dem, "A+")
        self.assertFalse(sel_eval["is_ml_model"])
        self.assertIsNotNone(sel_eval["limitation_note"])
        self.assertTrue(pd.isna(sel_eval["metrics_df"].iloc[0]["R² Score"]))

        # 3. Unviable shelf life (e.g. min_viable_shelf_days=50 > max 42d PRBC) -> 0 transfers
        net_state = build_demonstration_network_state(include_demo_hospitals=True)
        opt = optimize_blood_redistribution(net_state, component="PRBC", min_viable_shelf_days=50)
        self.assertTrue(opt["recommendations_df"].empty)

    def test_digital_twin_sensitivity_and_multi_group_surge(self):
        self.assertIn("Multi-Group Broad Surge", DIGITAL_TWIN_SCENARIOS)
        low_surge = run_digital_twin_simulation(
            scenario_name="Multi-Group Broad Surge",
            demand_increase_pct=20,
            inventory_scale_pct=120,
            affected_hospitals=2,
            disruption_level="No disruption",
            duration_days=5,
            target_surge_groups=["O-", "A+"],
            seed=7,
        )
        high_surge = run_digital_twin_simulation(
            scenario_name="Multi-Group Broad Surge",
            demand_increase_pct=180,
            inventory_scale_pct=50,
            affected_hospitals=4,
            disruption_level="Moderate disruption",
            duration_days=5,
            target_surge_groups=["O-", "O+", "A+", "B+"],
            seed=7,
        )
        self.assertGreater(
            high_surge["strategy_results"]["Baseline"]["demand_generated"],
            low_surge["strategy_results"]["Baseline"]["demand_generated"],
        )
        self.assertIn("transfer_log_df", high_surge)
        self.assertGreaterEqual(len(get_inventory_assumptions()), 4)


if __name__ == "__main__":
    unittest.main()
