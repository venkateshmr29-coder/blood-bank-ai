"""
Automated Clinical Executive Audit & Operational Report Generator.

Generates formal clinical audit reports, inventory safety analyses, and AI forecasting
benchmarks suitable for hospital medical boards, emergency management directors,
and academic review evaluations.
"""

from datetime import datetime
from typing import Any, Dict, Optional, Tuple
import pandas as pd


def calculate_facility_readiness_score(inventory_df: pd.DataFrame) -> Tuple[int, str]:
    """Computes a 0-100 composite preparedness index for the blood bank."""
    inv = inventory_df.set_index("blood_group")["available_units"].to_dict()
    thresh = inventory_df.set_index("blood_group")["low_stock_threshold"].to_dict()

    points = 100
    for bg, units in inv.items():
        th = thresh.get(bg, 10)
        if units == 0:
            points -= 15
        elif units < th:
            points -= 8
        elif units < th * 1.5:
            points -= 2

    score = max(20, min(100, points))
    if score >= 85:
        rating = "Tier 1 — High Emergency Readiness"
    elif score >= 65:
        rating = "Tier 2 — Moderate Buffer (Active Monitoring)"
    else:
        rating = "Tier 3 — Critical Surge Vulnerability"
    return score, rating


def generate_audit_report_markdown(
    inventory_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    key_forecasts: Dict[str, int],
    facility_name: str = "District Hospital",
    horizon: int = 7,
    active_model_name: str = "Weighted Ensemble (AI Stacking)",
    group_horizon_forecasts: Optional[Dict[str, int]] = None,
    redistribution_summary: Optional[Dict[str, Any]] = None,
    simulation_summary: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Assembles a comprehensive clinical audit report in GitHub-Flavored Markdown
    synthesizing unified forecasts, inventory health, model evaluation, OR-Tools
    redistribution, and SimPy Digital Twin findings.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    score, rating = calculate_facility_readiness_score(inventory_df)

    inv_dict = inventory_df.set_index("blood_group")["available_units"].to_dict()
    thresh_dict = inventory_df.set_index("blood_group")["low_stock_threshold"].to_dict()
    exp_dict = inventory_df.set_index("blood_group")["units_expiring_soon"].to_dict()
    total_units = sum(inv_dict.values())
    total_exp = sum(exp_dict.values())

    # Format inventory + unified forecast balance table
    inv_rows = []
    for bg in sorted(inv_dict.keys()):
        stk = inv_dict.get(bg, 0)
        th = thresh_dict.get(bg, 10)
        ex = exp_dict.get(bg, 0)
        fc_val = group_horizon_forecasts.get(bg) if group_horizon_forecasts else None
        if fc_val is not None:
            net_bal = stk - fc_val
            fc_col = f"{fc_val}"
            net_col = f"{net_bal:+d}"
        else:
            fc_col = "—"
            net_col = "—"
        status = "🚨 Deficit" if (stk <= th or (fc_val is not None and stk < fc_val)) else "✅ Normal"
        inv_rows.append(f"| **{bg}** | {stk} | {th} | {fc_col} | {net_col} | {ex} | {status} |")
    inv_table_md = "\n".join(inv_rows)

    # Format benchmark table (distinguishing Train vs Held-Out Test metrics)
    bench_rows = []
    if not metrics_df.empty:
        for _, r in metrics_df.iterrows():
            tr_mae = r.get("Train MAE", "N/A")
            tr_r2 = r.get("Train R²", "N/A")
            te_mae = r.get("MAE (units/day)", "N/A")
            te_rmse = r.get("RMSE (units/day)", "N/A")
            te_mape = r.get("MAPE (%)", "N/A")
            te_r2 = r.get("R² Score", "N/A")
            mape_str = f"{te_mape}%" if te_mape is not None and str(te_mape) != "nan" else "N/A"
            bench_rows.append(
                f"| {r.get('model', 'N/A')} | {tr_mae if tr_mae is not None else 'N/A'} | "
                f"{tr_r2 if tr_r2 is not None else 'N/A'} | {te_mae if te_mae is not None else 'N/A'} | "
                f"{te_rmse if te_rmse is not None else 'N/A'} | {mape_str} | {te_r2 if te_r2 is not None else 'N/A'} |"
            )
    bench_table_md = "\n".join(bench_rows)

    extra_sections = ""
    if redistribution_summary:
        extra_sections += f"""
---

## 4. 🚚 Smart Inventory Redistribution (OR-Tools MILP) Summary

- **Optimization Solver:** {redistribution_summary.get('solver_used', 'Google OR-Tools (CBC MILP)')}
- **Recommended Inter-Hospital Transfers:** {redistribution_summary.get('total_transfers', 0)} routes ({redistribution_summary.get('total_recommended_units', 0)} units)
- **Shortage Units Identified:** {redistribution_summary.get('total_shortage_units', 0)} units (Coverage: {redistribution_summary.get('shortage_coverage_pct', 0.0):.1f}%)
"""
    if simulation_summary:
        extra_sections += f"""
---

## 5. 🧬 Blood Network Digital Twin (SimPy) Emergency Simulation Summary

- **Scenario:** {simulation_summary.get('scenario_name', 'N/A')}
- **Top Strategy:** {simulation_summary.get('best_strategy', 'N/A')}
- **Baseline Fulfilment:** {simulation_summary.get('baseline_pct', 'N/A')}% | **Forecast-Based:** {simulation_summary.get('forecast_pct', 'N/A')}% | **Optimized Redistribution:** {simulation_summary.get('optimized_pct', 'N/A')}%
"""

    report_md = f"""# 🩸 Clinical Blood Bank Operational Audit & AI Forecasting Report

**Healthcare Facility:** {facility_name}  
**Active Forecasting Model:** {active_model_name} ({horizon}-Day Horizon)  
**Audit Generated:** {timestamp}  
**Academic Alignment:** Vemana Institute of Technology — Department of CSE (Data Science)  
**Project Team:** Venkatesh M.R (1VI24CD045) • Tejas S (1VI24CD043) • Karthik S (1VI24CD018)  
**System Deployment:** [Live Web Application](https://venkateshmr29-coder-blood-bank-ai-app-98ipak.streamlit.app)

> **Academic Notice:** Designed for academic demonstration and research simulation. Not intended for clinical patient-care decisions. All recommendations require qualified blood-bank personnel approval.

---

## 1. 📊 Executive Summary & Readiness Assessment

- **Overall Facility Readiness Score:** **{score}/100** (`{rating}`)
- **Total Blood Units In-Bank:** **{total_units} units**
- **Units Expiring in $\le 72$ Hours:** **{total_exp} units**
- **{horizon}-Day Projected Demand ({active_model_name}):**
  - **A+:** `{key_forecasts.get('A+', 'N/A')} units`
  - **B+:** `{key_forecasts.get('B+', 'N/A')} units`
  - **O- (Universal Donor):** `{key_forecasts.get('O-', 'N/A')} units`
  - **AB+ (Universal Recipient):** `{key_forecasts.get('AB+', 'N/A')} units`

---

## 2. 📋 Real-Time Inventory, Forecast Demand & Net Balance Matrix

| Blood Group | Available (Units) | Reorder Threshold | Forecast ({horizon}d) | Projected Net Balance | Expiring Soon (<3d) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{inv_table_md}

---

## 3. 🔮 AI Multi-Model Forecasting & Chronological Holdout Benchmark

Evaluated on chronological Train / Validation / Held-Out Test splits (Training vs Held-Out Test metrics shown separately):

| Regressor Architecture | Train MAE | Train $R^2$ | Test MAE | Test RMSE | Test MAPE (%) | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{bench_table_md}
{extra_sections}
---

## 🏥 Operational Directives & Risk Mitigation Checklist

1. **Universal Donor Preservation:** Prioritize type-specific cross-matching before dispensing universal O- units.
2. **First-Expired, First-Out (FEFO) Protocol:** Issue units marked for $\le 72$-hour expiry to scheduled elective surgical wards immediately.
3. **Emergency Regional Rebalancing:** Coordinate inter-hospital OR-Tools transfer proposals whenever any blood group falls below safety reserve.
4. **Donor Drive Recruitment:** Mobilize eligible registered donors who have surpassed the mandatory 90-day cooldown period.

---

### ✍️ Sign-Off Block
- **Supervising Transfusion Medicine Specialist:** __________________________________
- **Lead Data Science Researcher:** Venkatesh M.R (1VI24CD045)
- **Status:** **ACADEMIC RESEARCH & DECISION-SUPPORT SIMULATION ONLY**
"""
    return report_md.strip()
