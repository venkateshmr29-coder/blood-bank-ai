"""
AI Blood Shortage Prediction & Demand Intelligence Engine (Feature 1).

Provides blood-group-wise (A+, A-, B+, B-, AB+, AB-, O+, O-) 7-, 14-, and 30-day
demand forecasting using XGBoost Regression with leak-free date/lag feature engineering
and chronological 80/20 validation benchmarked against a Simple Historical-Average Baseline.

Falls back transparently to a Rule-Based Statistical Forecast when historical
observations are insufficient (< 30 daily records), without fabricating ML metrics.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from blood_bank_ai.forecasting import (
    calculate_mape,
    detect_demand_anomalies,
    forecast_naive_with_bounds,
    forecast_with_confidence_bounds,
    get_feature_importances,
    get_xgboost_regressor,
    make_features,
    rule_based_forecast_with_bounds,
    train_and_evaluate_detailed,
)


BLOOD_GROUPS = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]

DI_FEATURE_COLUMNS = [
    "dow",
    "day",
    "month",
    "dayofyear",
    "weekofyear",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7",
]


def _get_xgb_regressor():
    """
    Returns an XGBRegressor instance if XGBoost and OpenMP load cleanly,
    otherwise falls back to sklearn GradientBoostingRegressor and reports engine name.
    """
    try:
        from xgboost import XGBRegressor

        model = XGBRegressor(
            n_estimators=120,
            learning_rate=0.06,
            max_depth=3,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1,
            verbosity=0,
        )
        return model, "XGBoost Regressor"
    except Exception:
        model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.06,
            max_depth=3,
            random_state=42,
        )
        return model, "Gradient Boosting (XGBoost Fallback)"


def build_demand_features(series_df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs leak-free date-based and lagged rolling features in chronological order.
    All lag and rolling aggregations are strictly shifted by >= 1 day.
    """
    data = series_df.sort_values("date").copy()
    data["date"] = pd.to_datetime(data["date"])
    data["dow"] = data["date"].dt.dayofweek
    data["day"] = data["date"].dt.day
    data["month"] = data["date"].dt.month
    data["dayofyear"] = data["date"].dt.dayofyear
    data["weekofyear"] = data["date"].dt.isocalendar().week.astype(int)
    data["is_weekend"] = (data["dow"] >= 5).astype(int)

    shifted = data["demand_units"].astype(float).shift(1)
    data["lag_1"] = shifted
    data["lag_7"] = data["demand_units"].astype(float).shift(7)
    data["lag_14"] = data["demand_units"].astype(float).shift(14)
    data["rolling_mean_7"] = shifted.rolling(7).mean()
    data["rolling_mean_14"] = shifted.rolling(14).mean()
    data["rolling_std_7"] = shifted.rolling(7).std().fillna(0.0)

    return data.dropna().reset_index(drop=True)


def _recursive_xgb_forecast(
    series_df: pd.DataFrame,
    model: Any,
    horizon: int = 30,
) -> pd.DataFrame:
    """Generates multi-step recursive daily predictions up to `horizon` days."""
    history = series_df.sort_values("date")[["date", "demand_units"]].copy()
    history["date"] = pd.to_datetime(history["date"])

    rows = []
    for _ in range(horizon):
        next_date = history["date"].max() + pd.Timedelta(days=1)
        vals = history["demand_units"].astype(float).to_numpy()
        dow = int(next_date.dayofweek)
        feat_row = {
            "dow": dow,
            "day": int(next_date.day),
            "month": int(next_date.month),
            "dayofyear": int(next_date.dayofyear),
            "weekofyear": int(next_date.isocalendar().week),
            "is_weekend": 1 if dow >= 5 else 0,
            "lag_1": float(vals[-1]),
            "lag_7": float(vals[-7]) if len(vals) >= 7 else float(vals.mean()),
            "lag_14": float(vals[-14]) if len(vals) >= 14 else float(vals.mean()),
            "rolling_mean_7": float(vals[-7:].mean()),
            "rolling_mean_14": float(vals[-14:].mean()),
            "rolling_std_7": float(np.std(vals[-7:], ddof=1)) if len(vals[-7:]) > 1 else 0.0,
        }
        pred = float(model.predict(pd.DataFrame([feat_row])[DI_FEATURE_COLUMNS])[0])
        pred_units = max(0.0, pred)
        rows.append({"date": next_date, "predicted_units": round(pred_units, 2)})
        history = pd.concat(
            [history, pd.DataFrame([{"date": next_date, "demand_units": pred_units}])],
            ignore_index=True,
        )
    return pd.DataFrame(rows)


def _rule_based_forecast(
    series_df: pd.DataFrame,
    pending_request_units: int = 0,
    fulfilled_request_units: int = 0,
    horizon: int = 30,
) -> Tuple[pd.DataFrame, str]:
    """
    Transparent rule-based demand projection when historical daily series is too short
    for ML (< 30 observations). Never fabricates ML metrics.
    """
    if series_df.empty:
        base_daily = max(1.0, (pending_request_units + fulfilled_request_units) / 7.0) if (pending_request_units + fulfilled_request_units) > 0 else 2.0
        last_date = pd.Timestamp.today().normalize()
        rationale = (
            "Rule-Based Fallback: No daily historical records found for this blood group; "
            f"using baseline rate of {base_daily:.1f} units/day derived from request activity."
        )
        rows = [
            {
                "date": last_date + pd.Timedelta(days=i + 1),
                "predicted_units": round(base_daily, 2),
            }
            for i in range(horizon)
        ]
        return pd.DataFrame(rows), rationale

    df = series_df.sort_values("date").copy()
    df["date"] = pd.to_datetime(df["date"])
    last_date = df["date"].max()
    overall_mean = float(df["demand_units"].mean())

    # If at least 7 rows exist, use day-of-week profile blended with overall mean
    dow_means = df.groupby(df["date"].dt.dayofweek)["demand_units"].mean().to_dict()
    rows = []
    for i in range(horizon):
        nxt = last_date + pd.Timedelta(days=i + 1)
        if len(df) >= 7 and nxt.dayofweek in dow_means:
            val = 0.6 * float(dow_means[nxt.dayofweek]) + 0.4 * overall_mean
        else:
            val = overall_mean
        rows.append({"date": nxt, "predicted_units": round(max(0.0, val), 2)})

    rationale = (
        f"Rule-Based Fallback ({len(df)} records < 30 minimum for ML): "
        f"projected using historical mean ({overall_mean:.1f} units/day)"
        + (" with day-of-week weighting." if len(df) >= 7 else ".")
    )
    return pd.DataFrame(rows), rationale


def summarize_hospital_requests_by_group(
    hospital_requests_df: Optional[pd.DataFrame],
) -> Dict[str, Dict[str, int]]:
    """
    Aggregates historical fulfilled and active pending hospital request volumes per blood group.
    """
    summary: Dict[str, Dict[str, int]] = {
        bg: {"pending_units": 0, "pending_count": 0, "fulfilled_units": 0, "fulfilled_count": 0, "total_units": 0}
        for bg in BLOOD_GROUPS
    }
    if hospital_requests_df is None or hospital_requests_df.empty:
        return summary

    for _, row in hospital_requests_df.iterrows():
        bg = str(row.get("Blood Group", "")).strip().upper()
        if bg not in summary:
            continue
        units = int(pd.to_numeric(row.get("Units Requested", 0), errors="coerce") or 0)
        status = str(row.get("Status", "")).lower()
        summary[bg]["total_units"] += max(0, units)
        if any(k in status for k in ["pending", "shortage"]):
            summary[bg]["pending_units"] += max(0, units)
            summary[bg]["pending_count"] += 1
        elif any(k in status for k in ["fulfilled", "dispatched", "approved"]):
            summary[bg]["fulfilled_units"] += max(0, units)
            summary[bg]["fulfilled_count"] += 1

    return summary


def classify_shortage_risk_4tier(
    available_units: int,
    low_stock_threshold: int,
    expiring_soon: int,
    pred_7d: int,
    pred_14d: int,
    pred_30d: int,
    pending_request_units: int = 0,
    fulfilled_request_units: int = 0,
    recent_trend_pct: float = 0.0,
    model_used: str = "XGBoost Regressor",
    top_driver: str = "rolling_mean_7",
) -> Dict[str, Any]:
    """
    Classifies shortage risk into 4 transparent tiers:
    - Low Risk
    - Medium Risk
    - High Risk
    - Critical Risk
    And constructs an evidence-based natural-language explanation.
    """
    effective_available = max(0, int(available_units) - int(pending_request_units))
    daily_proj = max(pred_7d / 7.0, 0.1)
    days_of_supply = round(effective_available / daily_proj, 1) if pred_7d > 0 else 999.0

    # Strict inventory balance: Available Stock - Forecast Demand
    projected_net_7d = int(available_units) - int(pred_7d)
    projected_net_14d = int(available_units) - int(pred_14d)
    projected_net_30d = int(available_units) - int(pred_30d)

    # Pending-adjusted effective balance for shortage risk escalation
    net_7d = effective_available - pred_7d
    net_14d = effective_available - pred_14d
    net_30d = effective_available - pred_30d

    # Excess expiring units that risk wastage before 3-day consumption
    expected_3d = daily_proj * 3.0
    unusable_expiry_risk = max(0, int(round(expiring_soon - expected_3d)))
    usable_post_expiry_14d = max(0, effective_available - unusable_expiry_risk)

    reasons: List[str] = []

    if available_units <= 0 or effective_available < pred_7d * 0.65 or (net_7d < 0 and available_units <= low_stock_threshold):
        risk_level = "Critical Risk"
        risk_badge = "🚨 Critical Risk"
    elif net_7d < 0 or days_of_supply < 7.0 or available_units <= low_stock_threshold:
        risk_level = "High Risk"
        risk_badge = "🔴 High Risk"
    elif usable_post_expiry_14d < pred_14d or days_of_supply < 14.0 or (expiring_soon > max(1, available_units * 0.25)):
        risk_level = "Medium Risk"
        risk_badge = "🟠 Medium Risk"
    else:
        risk_level = "Low Risk"
        risk_badge = "🟢 Low Risk"

    # Build transparent explanation
    if available_units <= 0:
        reasons.append("Zero physical units currently on hand.")
    elif net_7d < 0:
        reasons.append(
            f"7-day projected demand ({pred_7d}u) exceeds net available stock ({effective_available}u) by {abs(net_7d)} units (~{days_of_supply}d supply)."
        )
    elif net_14d < 0:
        reasons.append(
            f"Stock covers 7-day demand ({pred_7d}u) but faces a {abs(net_14d)}-unit deficit over 14 days ({pred_14d}u)."
        )
    else:
        reasons.append(
            f"Net stock ({effective_available}u) covers both 7-day ({pred_7d}u) and 14-day ({pred_14d}u) demand ({days_of_supply}d supply)."
        )

    if available_units <= low_stock_threshold:
        reasons.append(f"On-hand stock ({available_units}u) is at/below safety threshold ({low_stock_threshold}u).")

    if pending_request_units > 0:
        reasons.append(f"{pending_request_units}u committed to pending/shortage hospital requests.")

    if expiring_soon > 0:
        reasons.append(f"{expiring_soon}u expiring within 72h (potential waste risk: {unusable_expiry_risk}u).")

    if abs(recent_trend_pct) >= 10.0:
        direction = "surge" if recent_trend_pct > 0 else "decline"
        reasons.append(f"Recent 7-day demand shows a {recent_trend_pct:+.1f}% {direction} vs prior 14-day baseline.")

    if any(k in model_used for k in ("XGBoost", "Ensemble", "Gradient Boosting", "Random Forest", "Regression")):
        reasons.append(f"Forecast generated by {model_used} (top signal: {top_driver}).")
    else:
        reasons.append(f"Generated via {model_used} (insufficient history for ML).")

    return {
        "risk_level": risk_level,
        "risk_badge": risk_badge,
        "effective_available": effective_available,
        "days_of_supply": days_of_supply,
        "projected_net_7d": projected_net_7d,
        "projected_net_14d": projected_net_14d,
        "projected_net_30d": projected_net_30d,
        "net_7d": net_7d,
        "net_14d": net_14d,
        "net_30d": net_30d,
        "explanation": " ".join(reasons),
    }


def forecast_group_demand_intelligence(
    group_df: pd.DataFrame,
    blood_group: str,
    available_units: int,
    low_stock_threshold: int = 10,
    expiring_soon: int = 0,
    pending_request_units: int = 0,
    fulfilled_request_units: int = 0,
    selected_model: str = "Weighted Ensemble (AI Stacking)",
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """
    Runs end-to-end 7/14/30-day forecasting and chronological Train/Validation/Test
    validation for one blood group using the unified forecasting engine.
    Falls back transparently to Rule-Based Statistical Projection when < 30 observations exist,
    without fabricating ML metrics.
    """
    clean_df = group_df.sort_values("date").copy() if not group_df.empty else pd.DataFrame(columns=["date", "demand_units"])
    if not clean_df.empty:
        clean_df["date"] = pd.to_datetime(clean_df["date"])
        if "blood_group" not in clean_df.columns:
            clean_df["blood_group"] = blood_group

    # Compute recent 7d vs prior 14d trend
    recent_trend_pct = 0.0
    if len(clean_df) >= 14:
        last7 = float(clean_df.tail(7)["demand_units"].mean())
        prev14 = float(clean_df.iloc[-21:-7]["demand_units"].mean()) if len(clean_df) >= 21 else float(clean_df.iloc[:-7]["demand_units"].mean())
        if prev14 > 0:
            recent_trend_pct = ((last7 - prev14) / prev14) * 100.0

    anomalies_df = detect_demand_anomalies(clean_df) if len(clean_df) >= 14 else pd.DataFrame()
    feat_df = make_features(clean_df) if len(clean_df) >= 20 else pd.DataFrame()

    reliability_warning: Optional[str] = None
    split_metadata: Dict[str, Any] = {}
    metrics_table = pd.DataFrame()

    if len(clean_df) >= 30 and len(feat_df) >= 15:
        eval_res = train_and_evaluate_detailed(clean_df, refit_target=selected_model)
        models = eval_res["models"]
        train_df = eval_res["train"]
        test_df = eval_res["test"]
        metrics_table = eval_res["metrics_df"]
        split_metadata = eval_res["metadata"]

        chosen_name = selected_model
        if chosen_name not in metrics_table["model"].values:
            # Handle XGBoost fallback label or default to Weighted Ensemble
            if chosen_name == "XGBoost" and split_metadata.get("xgb_label") in metrics_table["model"].values:
                chosen_name = split_metadata["xgb_label"]
            else:
                chosen_name = "Weighted Ensemble (AI Stacking)"

        eval_idx = metrics_table.set_index("model")
        sel_row = eval_idx.loc[chosen_name]
        ml_mae = float(sel_row["MAE (units/day)"])
        ml_rmse = float(sel_row["RMSE (units/day)"])
        ml_mape = float(sel_row["MAPE (%)"])
        ml_r2 = float(sel_row["R² Score"])
        train_mae = float(sel_row["Train MAE"])
        train_rmse = float(sel_row["Train RMSE"])
        train_r2 = float(sel_row["Train R²"])

        # Historical-average baseline evaluated strictly on the SAME held-out test split
        y_train_mean = float(train_df["demand_units"].mean())
        y_test = test_df["demand_units"].to_numpy(dtype=float)
        y_pred_hist_avg = np.maximum(0.0, test_df["rolling_mean_14"].to_numpy(dtype=float))
        if len(y_pred_hist_avg) == 0 or np.isnan(y_pred_hist_avg).any():
            y_pred_hist_avg = np.full(len(y_test), y_train_mean)

        base_mae = round(float(mean_absolute_error(y_test, y_pred_hist_avg)), 3)
        base_rmse = round(float(np.sqrt(mean_squared_error(y_test, y_pred_hist_avg))), 3)
        base_mape = round(calculate_mape(y_test, y_pred_hist_avg), 2)
        base_r2 = round(float(r2_score(y_test, y_pred_hist_avg)), 3) if (len(y_test) > 1 and np.std(y_test) > 0) else 0.0

        # Canonical 30-day forward forecast with uncertainty intervals
        if chosen_name == "7-day seasonal naive":
            fc_raw = forecast_naive_with_bounds(
                clean_df, rmse=ml_rmse, horizon=30, confidence_level=confidence_level
            )
        else:
            fc_raw = forecast_with_confidence_bounds(
                clean_df, models[chosen_name], rmse=ml_rmse, horizon=30, confidence_level=confidence_level
            )

        fc_30_df = fc_raw.rename(columns={"predicted_demand_units": "predicted_units"}).copy()

        # Feature importance
        if chosen_name in models:
            imp_df = get_feature_importances(models[chosen_name])
            if not imp_df.empty:
                top_driver = str(imp_df.iloc[0]["Feature"])
                feature_importance_df = imp_df.rename(columns={"Importance (%)": "ImportancePct"})
            else:
                top_driver = "rolling_mean_7"
                feature_importance_df = pd.DataFrame()
        else:
            top_driver = "lag_7"
            feature_importance_df = pd.DataFrame()

        recent_mean_14 = float(clean_df["demand_units"].tail(14).mean())
        baseline_fc_df = fc_30_df[["date"]].copy()
        baseline_fc_df["baseline_units"] = round(recent_mean_14, 2)

        method_used = chosen_name
        is_ml_model = True
        reliability_warning = split_metadata.get("reliability_warning")
        method_note = (
            f"Trained {chosen_name} on {split_metadata['train_rows']} train rows, tuned ensemble weights on "
            f"{split_metadata['val_rows']} validation rows, and evaluated on {split_metadata['test_rows']} unseen test days."
        )
    else:
        fc_raw, metrics_table, fallback_note = rule_based_forecast_with_bounds(
            clean_df, horizon=30, confidence_level=confidence_level
        )
        fc_30_df = fc_raw.rename(columns={"predicted_demand_units": "predicted_units"}).copy()
        # If series is completely empty, incorporate pending/fulfilled request activity cleanly
        if clean_df.empty and (pending_request_units + fulfilled_request_units) > 0:
            base_daily = max(1, int(round((pending_request_units + fulfilled_request_units) / 7.0)))
            fc_30_df["predicted_units"] = base_daily
            fc_30_df["lower_bound"] = max(0, base_daily - 1)
            fc_30_df["upper_bound"] = base_daily + 2

        baseline_fc_df = fc_30_df[["date"]].copy()
        baseline_fc_df["baseline_units"] = fc_30_df["predicted_units"]
        method_used = "Rule-Based Fallback"
        is_ml_model = False
        ml_mae = None
        ml_rmse = None
        ml_mape = None
        ml_r2 = None
        train_mae = None
        train_rmse = None
        train_r2 = None
        base_mae = None
        base_rmse = None
        base_mape = None
        base_r2 = None
        top_driver = "historical_mean"
        feature_importance_df = pd.DataFrame()
        method_note = fallback_note
        reliability_warning = fallback_note

    pred_7d = int(round(float(fc_30_df.head(7)["predicted_units"].sum())))
    pred_14d = int(round(float(fc_30_df.head(14)["predicted_units"].sum())))
    pred_30d = int(round(float(fc_30_df.head(30)["predicted_units"].sum())))

    base_7d = int(round(float(baseline_fc_df.head(7)["baseline_units"].sum())))
    base_14d = int(round(float(baseline_fc_df.head(14)["baseline_units"].sum())))
    base_30d = int(round(float(baseline_fc_df.head(30)["baseline_units"].sum())))

    risk_info = classify_shortage_risk_4tier(
        available_units=available_units,
        low_stock_threshold=low_stock_threshold,
        expiring_soon=expiring_soon,
        pred_7d=pred_7d,
        pred_14d=pred_14d,
        pred_30d=pred_30d,
        pending_request_units=pending_request_units,
        fulfilled_request_units=fulfilled_request_units,
        recent_trend_pct=recent_trend_pct,
        model_used=method_used,
        top_driver=top_driver,
    )

    return {
        "blood_group": blood_group,
        "observations": len(clean_df),
        "method_used": method_used,
        "is_ml_model": is_ml_model,
        "method_note": method_note,
        "reliability_warning": reliability_warning,
        "available_units": int(available_units),
        "low_stock_threshold": int(low_stock_threshold),
        "expiring_soon": int(expiring_soon),
        "pending_request_units": int(pending_request_units),
        "fulfilled_request_units": int(fulfilled_request_units),
        "pred_7d": pred_7d,
        "pred_14d": pred_14d,
        "pred_30d": pred_30d,
        "baseline_7d": base_7d,
        "baseline_14d": base_14d,
        "baseline_30d": base_30d,
        "ml_mae": ml_mae,
        "ml_rmse": ml_rmse,
        "ml_mape": ml_mape,
        "ml_r2": ml_r2,
        "train_mae": train_mae,
        "train_rmse": train_rmse,
        "train_r2": train_r2,
        "baseline_mae": base_mae,
        "baseline_rmse": base_rmse,
        "baseline_mape": base_mape,
        "baseline_r2": base_r2,
        "recent_trend_pct": round(recent_trend_pct, 1),
        "top_driver": top_driver,
        "feature_importance_df": feature_importance_df,
        "metrics_table": metrics_table,
        "split_metadata": split_metadata,
        "anomalies_df": anomalies_df,
        "anomalies_count": len(anomalies_df),
        "forecast_30d_df": fc_30_df.merge(baseline_fc_df, on="date", how="left"),
        **risk_info,
    }


def compute_network_demand_intelligence(
    demand_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    hospital_requests_df: Optional[pd.DataFrame] = None,
    selected_model: str = "Weighted Ensemble (AI Stacking)",
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """
    Runs AI Demand Intelligence across all 8 blood groups individually using the unified
    forecasting engine. Returns summary table, per-group detailed outputs, shortage alerts,
    and Train vs Held-Out Test validation comparison.
    """
    inv_map = (
        inventory_df.set_index("blood_group").to_dict(orient="index")
        if not inventory_df.empty
        else {}
    )
    req_summary = summarize_hospital_requests_by_group(hospital_requests_df)

    group_results: Dict[str, Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []
    benchmark_rows: List[Dict[str, Any]] = []

    for bg in BLOOD_GROUPS:
        gdf = demand_df[demand_df["blood_group"] == bg].copy() if not demand_df.empty else pd.DataFrame()
        inv_entry = inv_map.get(bg, {})
        avail = int(inv_entry.get("available_units", 0))
        thresh = int(inv_entry.get("low_stock_threshold", 10))
        exp = int(inv_entry.get("units_expiring_soon", 0))
        reqs = req_summary.get(bg, {})

        res = forecast_group_demand_intelligence(
            group_df=gdf,
            blood_group=bg,
            available_units=avail,
            low_stock_threshold=thresh,
            expiring_soon=exp,
            pending_request_units=reqs.get("pending_units", 0),
            fulfilled_request_units=reqs.get("fulfilled_units", 0),
            selected_model=selected_model,
            confidence_level=confidence_level,
        )
        group_results[bg] = res

        summary_rows.append(
            {
                "Blood Group": bg,
                "Available Stock": res["available_units"],
                "Pending Req": res["pending_request_units"],
                "7-Day Demand": res["pred_7d"],
                "14-Day Demand": res["pred_14d"],
                "30-Day Demand": res["pred_30d"],
                "7-Day Net Balance": res["projected_net_7d"],
                "14-Day Net Balance": res["projected_net_14d"],
                "30-Day Net Balance": res["projected_net_30d"],
                "Days of Supply": res["days_of_supply"],
                "Expiring (<3d)": res["expiring_soon"],
                "Anomalies": res["anomalies_count"],
                "Shortage Risk": res["risk_badge"],
                "Risk Tier": res["risk_level"],
                "Forecast Engine": res["method_used"],
                "Risk Explanation": res["explanation"],
            }
        )

        benchmark_rows.append(
            {
                "Blood Group": bg,
                "Observations": res["observations"],
                "Active Engine": res["method_used"],
                "Train MAE": res["train_mae"] if res["is_ml_model"] else "N/A",
                "Train R²": res["train_r2"] if res["is_ml_model"] else "N/A",
                "Test MAE": res["ml_mae"] if res["is_ml_model"] else "N/A (Rule-Based)",
                "Test RMSE": res["ml_rmse"] if res["is_ml_model"] else "N/A (Rule-Based)",
                "Test R²": res["ml_r2"] if res["is_ml_model"] else "N/A (Rule-Based)",
                "Hist-Avg Test MAE": res["baseline_mae"] if res["is_ml_model"] else "N/A (Rule-Based)",
                "Hist-Avg Test RMSE": res["baseline_rmse"] if res["is_ml_model"] else "N/A (Rule-Based)",
                "Validation": "Chronological Train/Val/Test" if res["is_ml_model"] else "Rule-Based Fallback (<30 rows)",
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    benchmark_df = pd.DataFrame(benchmark_rows)

    risk_counts = {
        tier: int((summary_df["Risk Tier"] == tier).sum())
        for tier in ["Critical Risk", "High Risk", "Medium Risk", "Low Risk"]
    }
    alert_groups = [
        res for res in group_results.values()
        if res["risk_level"] in ("Critical Risk", "High Risk")
    ]
    alert_groups.sort(key=lambda r: (0 if r["risk_level"] == "Critical Risk" else 1, r["projected_net_7d"]))

    return {
        "summary_df": summary_df,
        "benchmark_df": benchmark_df,
        "group_results": group_results,
        "risk_counts": risk_counts,
        "alert_groups": alert_groups,
        "total_7d_demand": int(summary_df["7-Day Demand"].sum()),
        "total_14d_demand": int(summary_df["14-Day Demand"].sum()),
        "total_30d_demand": int(summary_df["30-Day Demand"].sum()),
        "total_available_stock": int(summary_df["Available Stock"].sum()),
    }
