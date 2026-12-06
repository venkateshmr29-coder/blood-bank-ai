"""
Centralized Cross-Module Data, Forecasting, Inventory, and Risk Pipeline.

Provides a single source of truth for BloodGrid AI so every dashboard banner,
KPI card, AI Demand Intelligence view, Safety Stock planner, Redistribution
optimizer, Digital Twin simulator, Copilot, and Audit Report reads from the
exact same validated datasets, model evaluations, and demand predictions.
"""

from typing import Any, Dict, List, Optional
import pandas as pd

from blood_bank_ai.data import (
    VALID_BLOOD_GROUPS,
    validate_demand_dataframe,
)
from blood_bank_ai.demand_intelligence import (
    BLOOD_GROUPS,
    compute_network_demand_intelligence,
)
from blood_bank_ai.forecasting import (
    compute_stock_risk_status,
    detect_demand_anomalies,
    rule_based_forecast_with_bounds,
    train_and_evaluate_detailed,
)
from blood_bank_ai.inventory import compute_inventory_metrics


def build_core_forecast_state(
    demand_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    hospital_requests_df: Optional[pd.DataFrame] = None,
    selected_model: str = "Weighted Ensemble (AI Stacking)",
    lead_time: int = 2,
    service_level: float = 0.95,
) -> Dict[str, Any]:
    """
    Executes the centralized forecasting & inventory optimization pipeline
    across all 8 blood groups for up to a 30-day forward horizon.
    """
    validation_report: Dict[str, Any] = {}
    if demand_df is not None and not demand_df.empty:
        clean_demand_df, validation_report = validate_demand_dataframe(demand_df)
    else:
        clean_demand_df = pd.DataFrame(columns=["date", "blood_group", "demand_units"])

    di_result = compute_network_demand_intelligence(
        demand_df=clean_demand_df,
        inventory_df=inventory_df,
        hospital_requests_df=hospital_requests_df,
        selected_model=selected_model,
        confidence_level=service_level,
    )

    inv_map = (
        inventory_df.set_index("blood_group").to_dict(orient="index")
        if inventory_df is not None and not inventory_df.empty
        else {}
    )

    inventory_metrics_by_group: Dict[str, Dict[str, Any]] = {}
    for bg in BLOOD_GROUPS:
        gdf = clean_demand_df[clean_demand_df["blood_group"] == bg] if not clean_demand_df.empty else pd.DataFrame(columns=["demand_units"])
        avail = int(inv_map.get(bg, {}).get("available_units", 0))
        inventory_metrics_by_group[bg] = compute_inventory_metrics(
            current_stock=avail,
            history_demand=gdf["demand_units"] if not gdf.empty else pd.Series(dtype=float),
            lead_time_days=lead_time,
            service_level=service_level,
        )

    return {
        "demand_df": clean_demand_df,
        "validation_report": validation_report,
        "di_result": di_result,
        "inventory_metrics_by_group": inventory_metrics_by_group,
        "selected_model": selected_model,
        "lead_time": lead_time,
        "service_level": service_level,
    }


def evaluate_selected_group_models(
    demand_df: pd.DataFrame,
    selected_blood_group: str,
) -> Dict[str, Any]:
    """
    Runs detailed model training & Train/Validation/Test evaluation for the
    active blood group, with transparent rule-based fallback if history < 30 rows.
    Never fabricates accuracy metrics.
    """
    group_df = (
        demand_df[demand_df["blood_group"] == selected_blood_group].sort_values("date").copy()
        if demand_df is not None and not demand_df.empty
        else pd.DataFrame(columns=["date", "blood_group", "demand_units"])
    )
    try:
        detailed = train_and_evaluate_detailed(group_df)
        detailed["is_ml_model"] = True
        detailed["limitation_note"] = None
        return detailed
    except Exception as exc:
        fc_df, fallback_metrics, note = rule_based_forecast_with_bounds(group_df, horizon=30)
        return {
            "models": {},
            "features": group_df.copy(),
            "train": group_df.copy(),
            "val": pd.DataFrame(),
            "test": group_df.tail(max(1, int(len(group_df) * 0.2))).copy() if not group_df.empty else pd.DataFrame(),
            "test_predictions": {},
            "train_predictions": {},
            "metrics_df": fallback_metrics,
            "metadata": {
                "train_rows": len(group_df),
                "val_rows": 0,
                "test_rows": 0,
                "xgb_label": "Rule-Based Statistical Fallback",
                "is_native_xgb": False,
                "ensemble_weights": {},
                "reliability_warning": note,
            },
            "is_ml_model": False,
            "limitation_note": f"{note} ({exc})",
            "fallback_forecast_df": fc_df,
        }


def get_horizon_snapshot(
    core_state: Dict[str, Any],
    selected_blood_group: str,
    forecast_horizon: int,
) -> Dict[str, Any]:
    """
    Slices the canonical 30-day centralized forecast state to the user's chosen
    `forecast_horizon` (1..30 days) and `selected_blood_group` so ALL dashboard
    KPIs, banners, charts, and reports stay 100% consistent.
    """
    horizon = max(1, min(30, int(forecast_horizon)))
    di_res = core_state["di_result"]
    group_results = di_res["group_results"]
    inv_metrics_map = core_state["inventory_metrics_by_group"]

    group_horizon_forecasts: Dict[str, int] = {}
    group_net_balances: Dict[str, int] = {}
    unified_rows: List[Dict[str, Any]] = []

    for bg in VALID_BLOOD_GROUPS:
        gres = group_results[bg]
        fc_30 = gres["forecast_30d_df"]
        fc_slice = fc_30.head(horizon).copy()
        fc_sum = int(round(float(fc_slice["predicted_units"].sum())))
        avail = int(gres["available_units"])
        net_balance = avail - fc_sum  # Exact formula: Available Stock - Forecast Demand

        group_horizon_forecasts[bg] = fc_sum
        group_net_balances[bg] = net_balance

        opt_m = inv_metrics_map[bg]
        rop_risk = compute_stock_risk_status(
            current_stock=avail,
            safety_stock=opt_m["safety_stock"],
            reorder_point=opt_m["reorder_point"],
            forecast_demand=fc_sum,
        )

        unified_rows.append(
            {
                "Blood Group": bg,
                "Current Units": avail,
                "Avg Daily Demand": opt_m["avg_daily_demand"],
                f"Forecast ({horizon}d)": fc_sum,
                f"Projected Net ({horizon}d)": net_balance,
                "Safety Stock": opt_m["safety_stock"],
                "Reorder Point (ROP)": opt_m["reorder_point"],
                "Days of Supply": opt_m["days_of_supply"],
                "Expiring Soon": gres["expiring_soon"],
                "ROP Risk": rop_risk["badge"],
                "AI Shortage Risk": gres["risk_badge"],
                "Suggested Replenish": opt_m["recommended_order"],
            }
        )

    active_bg = selected_blood_group if selected_blood_group in group_results else "A+"
    active_gres = group_results[active_bg]
    active_fc_df = (
        active_gres["forecast_30d_df"]
        .head(horizon)
        .rename(columns={"predicted_units": "predicted_demand_units"})
        .copy()
    )
    active_fc_sum = group_horizon_forecasts[active_bg]
    active_avail = int(active_gres["available_units"])
    active_net = active_avail - active_fc_sum
    active_opt = inv_metrics_map[active_bg]
    active_rop_risk = compute_stock_risk_status(
        current_stock=active_avail,
        safety_stock=active_opt["safety_stock"],
        reorder_point=active_opt["reorder_point"],
        forecast_demand=active_fc_sum,
    )

    key_forecasts = {bg: group_horizon_forecasts.get(bg, 0) for bg in ["A+", "B+", "O-", "AB+"]}

    return {
        "horizon": horizon,
        "selected_blood_group": active_bg,
        "key_forecasts": key_forecasts,
        "group_horizon_forecasts": group_horizon_forecasts,
        "group_net_balances": group_net_balances,
        "unified_summary_df": pd.DataFrame(unified_rows),
        "active_forecast_df": active_fc_df,
        "active_forecast_sum": active_fc_sum,
        "active_available_stock": active_avail,
        "active_threshold": int(active_gres["low_stock_threshold"]),
        "active_expiring": int(active_gres["expiring_soon"]),
        "active_net_balance": active_net,
        "active_opt_metrics": active_opt,
        "active_rop_risk": active_rop_risk,
        "active_ai_risk": active_gres,
        "active_anomalies_df": active_gres["anomalies_df"],
    }
