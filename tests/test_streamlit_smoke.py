"""
End-to-End Streamlit AppTest Smoke & Cross-Page Consistency Tests.
"""

import unittest
from streamlit.testing.v1 import AppTest


class StreamlitSmokeTests(unittest.TestCase):
    def test_app_boots_renders_all_tabs_and_preserves_forecast_consistency(self):
        at = AppTest.from_file("app.py", default_timeout=90)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions: {at.exception}")
        tab_labels = [t.label for t in at.tabs]
        self.assertIn("🧠 AI Demand Intelligence", tab_labels)
        self.assertIn("🚚 Smart Inventory Redistribution", tab_labels)
        self.assertIn("🧬 Blood Network Digital Twin", tab_labels)
        self.assertIn("🩺 Executive Dashboard & Audit Report", tab_labels)
        self.assertEqual(len(at.tabs), 21)  # 15 main tabs + 6 Live Data Studio sub-tabs

        # Verify KPI row for A+ matches the top Expected Results banner A+ value
        metrics = {m.label: m.value for m in at.metric}
        self.assertIn("Current Stock (A+)", metrics)
        self.assertIn("Forecast Demand (7d)", metrics)
        self.assertIn("Projected Net Balance", metrics)

        stock_val = int(metrics["Current Stock (A+)"].split()[0])
        fc_val = int(metrics["Forecast Demand (7d)"].split()[0])
        net_val = int(metrics["Projected Net Balance"].split()[0])
        self.assertEqual(net_val, stock_val - fc_val)

        # Check top banner HTML contains exact same A+ forecast value
        banner_html = " ".join(md.value for md in at.markdown)
        self.assertIn(f"{fc_val} <span", banner_html)
        self.assertIn("PREDICT", banner_html)

        # Change forecast horizon to 14 days and verify recalculation
        horizon_slider = next(s for s in at.slider if "Forecast Horizon" in s.label)
        horizon_slider.set_value(14).run()
        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions after horizon change: {at.exception}")
        metrics_14 = {m.label: m.value for m in at.metric}
        self.assertIn("Forecast Demand (14d)", metrics_14)
        fc_14 = int(metrics_14["Forecast Demand (14d)"].split()[0])
        net_14 = int(metrics_14["Projected Net Balance"].split()[0])
        self.assertEqual(net_14, stock_val - fc_14)
        self.assertGreater(fc_14, fc_val)

        # Switch blood group to O-
        bg_sel = next(s for s in at.sidebar.selectbox if s.label == "Select Blood Group")
        bg_sel.select("O-").run()
        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions after blood group switch: {at.exception}")
        metrics_o_neg = {m.label: m.value for m in at.metric}
        self.assertIn("Current Stock (O-)", metrics_o_neg)


if __name__ == "__main__":
    unittest.main()
