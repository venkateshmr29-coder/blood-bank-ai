import unittest
import pandas as pd

from blood_bank_ai.redistribution import (
    CLINICAL_SAFETY_NOTICE,
    build_demonstration_network_state,
    is_component_compatible,
    optimize_blood_redistribution,
)


class RedistributionTests(unittest.TestCase):
    def test_component_compatibility_rules(self):
        ok_rbc, m_rbc = is_component_compatible("O-", "A+", "PRBC")
        self.assertTrue(ok_rbc)
        self.assertEqual(m_rbc, "Compatible RBC Substitute")

        bad_rbc, _ = is_component_compatible("A+", "O-", "Whole Blood")
        self.assertFalse(bad_rbc)

        ok_plt, m_plt = is_component_compatible("AB+", "O-", "Platelets")
        self.assertTrue(ok_plt)
        self.assertEqual(m_plt, "Compatible Plasma/Platelet ABO")

    def test_ortools_optimization_respects_reserves_capacity_and_shelf_life(self):
        net_state = build_demonstration_network_state(include_demo_hospitals=True)
        opt = optimize_blood_redistribution(
            network_state=net_state,
            component="PRBC",
            allow_compatible_substitutes=True,
            min_viable_shelf_days=3,
        )
        self.assertEqual(opt["clinical_notice"], CLINICAL_SAFETY_NOTICE)
        rec_df = opt["recommendations_df"]
        self.assertIsInstance(rec_df, pd.DataFrame)
        self.assertGreater(len(rec_df), 0)

        # Verify every recommendation respects shelf life >= 3 and capacity constraints
        for _, row in rec_df.iterrows():
            self.assertGreaterEqual(row["Shelf Life (Days)"], 3)
            self.assertLessEqual(row["Recommended Units"], row["Route Capacity (Units)"])
            self.assertNotEqual(row["Source Hospital"], row["Destination Hospital"])
            self.assertTrue(len(row["Recommendation Reason"]) > 10)

        # Verify total outgoing per (Source Hospital, Source Group) does not exceed total available - reserve
        surplus_lookup = (
            net_state["network_df"]
            .set_index(["Hospital", "Blood Group"])["Surplus Units"]
            .to_dict()
        )
        sent = rec_df.groupby(["Source Hospital", "Source Group"])["Recommended Units"].sum().to_dict()
        for (src_h, src_bg), qty in sent.items():
            self.assertLessEqual(qty, surplus_lookup.get((src_h, src_bg), 0))

    def test_exact_match_only_filter(self):
        net_state = build_demonstration_network_state(include_demo_hospitals=True)
        opt = optimize_blood_redistribution(
            network_state=net_state,
            component="PRBC",
            allow_compatible_substitutes=False,
            min_viable_shelf_days=3,
        )
        rec_df = opt["recommendations_df"]
        if not rec_df.empty:
            self.assertTrue((rec_df["Compatibility"] == "Exact Match").all())


if __name__ == "__main__":
    unittest.main()
