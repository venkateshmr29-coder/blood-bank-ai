"""
Time-Series Feature Engineering and Multi-Model Forecasting Engine.

Trains and benchmarks Machine Learning regressors (Random Forest,
Gradient Boosting, Ridge Regression) against a 7-day seasonal naive baseline.
Provides recursive multi-step forecasting with uncertainty intervals and
feature importance interpretability.
"""

from typing import Dict, List, Optional, Tuple, Any
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=RuntimeWarning)


FEATURE_COLUMNS = [
    "dow",
    "month",
    "dayofyear",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
]


def make_features(series_df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs time-based and lag features for chronological modeling.
    Excludes the target day from rolling windows to prevent data leakage.
    """
    data = series_df.sort_values("date").copy()
    data["dow"] = data["date"].dt.dayofweek
    data["month"] = data["date"].dt.month
    data["dayofyear"] = data["date"].dt.dayofyear
    data["lag_1"] = data["demand_units"].shift(1)
    data["lag_7"] = data["demand_units"].shift(7)
    data["lag_14"] = data["demand_units"].shift(14)
    data["rolling_mean_7"] = data["demand_units"].shift(1).rolling(7).mean()
    data["rolling_mean_14"] = data["demand_units"].shift(1).rolling(14).mean()
    return data.dropna().reset_index(drop=True)


def calculate_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Computes Mean Absolute Percentage Error, ignoring zero-actual records."""
    mask = actual > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100.0)


def get_xgboost_regressor() -> Tuple[Any, str, bool]:
    """
    Returns (model, model_label, is_native_xgb).
    Uses genuine xgboost.XGBRegressor when OpenMP runtime loads cleanly;
    otherwise falls back transparently to sklearn GradientBoostingRegressor.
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
        return model, "XGBoost", True
    except Exception:
        model = GradientBoostingRegressor(
            n_estimators=70,
            learning_rate=0.06,
            max_depth=3,
            random_state=42,
        )
        return model, "XGBoost (GB Fallback)", False


class WeightedEnsembleRegressor:
    """
    Weighted Stacking Ensemble of diverse regressors (XGBoost, Gradient Boosting,
    Random Forest, and Ridge Regression).
    Weights are inversely proportional to chronological VALIDATION split RMSE
    (never fitted on held-out test data to prevent data leakage).
    """

    def __init__(self, models: Dict[str, Any], weights: Dict[str, float]):
        self.models = models
        total_w = sum(weights.values())
        if total_w <= 0:
            self.weights = {k: 1.0 / len(weights) for k in weights}
        else:
            self.weights = {k: v / total_w for k, v in weights.items()}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = np.zeros(len(X))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for name, model in self.models.items():
                w = self.weights.get(name, 0.0)
                preds += w * np.maximum(0, model.predict(X))
        return np.maximum(0, preds)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for model in self.models.values():
                model.fit(X, y)
        return self

    @property
    def feature_importances_(self) -> np.ndarray:
        total_imp = np.zeros(len(FEATURE_COLUMNS))
        for name, model in self.models.items():
            w = self.weights.get(name, 0.0)
            if hasattr(model, "feature_importances_"):
                imp = model.feature_importances_
                s = np.sum(imp)
                norm_imp = imp / s if s > 0 else imp
                total_imp += w * norm_imp
            elif hasattr(model, "coef_"):
                c = np.abs(model.coef_)
                s = np.sum(c)
                norm_c = c / s if s > 0 else c
                total_imp += w * norm_c
        total_s = np.sum(total_imp)
        return total_imp / total_s if total_s > 0 else total_imp


def chronological_train_val_test_split(
    features: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Performs a strict chronological Train / Validation / Test split without shuffling.
    - For n >= 30: ~65% Train, ~15% Validation, ~20% Held-out Test.
    - For 15 <= n < 30: proportional split guaranteeing >= 2 rows per split.
    """
    n = len(features)
    if n < 15:
        raise ValueError("At least 30 daily records (>= 15 lag-engineered rows) are required for ML splitting.")

    if n >= 30:
        train_end = int(n * 0.65)
        val_end = int(n * 0.80)
    else:
        train_end = max(8, int(n * 0.60))
        val_end = max(train_end + 3, int(n * 0.80))

    train_end = min(train_end, n - 4)
    val_end = min(max(val_end, train_end + 2), n - 2)

    train = features.iloc[:train_end].copy()
    val = features.iloc[train_end:val_end].copy()
    test = features.iloc[val_end:].copy()
    return train, val, test


def train_and_evaluate_detailed(
    group_df: pd.DataFrame,
    refit_target: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Trains multiple models using a leak-free chronological Train / Validation / Test split:
    - Fits base regressors (Linear, Ridge, RF, GB, XGBoost/fallback) on Train ONLY.
    - Learns Weighted Ensemble (AI Stacking) inverse-RMSE weights on Validation ONLY.
    - Evaluates Training metrics (Train MAE/RMSE/R²) and Held-out Test metrics (Test MAE/RMSE/MAPE/R²).
    - Refits models on full feature history AFTER evaluation strictly for forward forecasting.
    """
    features = make_features(group_df)
    if len(features) < 15:
        raise ValueError("At least 30 daily records are required for time-series ML forecasting.")

    train, val, test = chronological_train_val_test_split(features)
    xgb_model, xgb_label, is_native_xgb = get_xgboost_regressor()

    models: Dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=60, max_depth=12, random_state=42, min_samples_leaf=2, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=70, learning_rate=0.06, max_depth=2, random_state=42
        ),
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        xgb_label: xgb_model,
    }

    y_train = train["demand_units"].to_numpy(dtype=float)
    y_val = val["demand_units"].to_numpy(dtype=float)
    y_test = test["demand_units"].to_numpy(dtype=float)

    train_predictions: Dict[str, np.ndarray] = {
        "7-day seasonal naive": np.maximum(0.0, train["lag_7"].to_numpy(dtype=float))
    }
    val_predictions: Dict[str, np.ndarray] = {
        "7-day seasonal naive": np.maximum(0.0, val["lag_7"].to_numpy(dtype=float))
    }
    test_predictions: Dict[str, np.ndarray] = {
        "7-day seasonal naive": np.maximum(0.0, test["lag_7"].to_numpy(dtype=float))
    }

    X_tr = train[FEATURE_COLUMNS]
    X_va = val[FEATURE_COLUMNS]
    X_te = test[FEATURE_COLUMNS]

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for name, model in models.items():
            model.fit(X_tr, train["demand_units"])
            train_predictions[name] = np.maximum(0.0, model.predict(X_tr))
            val_predictions[name] = np.maximum(0.0, model.predict(X_va))
            test_predictions[name] = np.maximum(0.0, model.predict(X_te))

    # Learn Weighted Ensemble weights strictly from VALIDATION split (no test-set leakage)
    ensemble_candidates = [xgb_label, "Gradient Boosting", "Random Forest", "Ridge Regression"]
    ensemble_weights: Dict[str, float] = {}
    for cname in ensemble_candidates:
        v_pred = val_predictions[cname]
        v_rmse = float(np.sqrt(mean_squared_error(y_val, v_pred)))
        ensemble_weights[cname] = 1.0 / max(v_rmse, 1e-4)

    ensemble_model = WeightedEnsembleRegressor(
        models={k: models[k] for k in ensemble_candidates},
        weights=ensemble_weights,
    )
    models["Weighted Ensemble (AI Stacking)"] = ensemble_model
    train_predictions["Weighted Ensemble (AI Stacking)"] = ensemble_model.predict(X_tr)
    val_predictions["Weighted Ensemble (AI Stacking)"] = ensemble_model.predict(X_va)
    test_predictions["Weighted Ensemble (AI Stacking)"] = ensemble_model.predict(X_te)

    metrics = []
    for name, pred in test_predictions.items():
        tr_pred = train_predictions[name]
        tr_mae = float(mean_absolute_error(y_train, tr_pred))
        tr_rmse = float(np.sqrt(mean_squared_error(y_train, tr_pred)))
        tr_r2 = float(r2_score(y_train, tr_pred)) if (len(y_train) > 1 and np.std(y_train) > 0) else 0.0

        mae = float(mean_absolute_error(y_test, pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        mape = calculate_mape(y_test, pred)
        r2 = float(r2_score(y_test, pred)) if (len(y_test) > 1 and np.std(y_test) > 0) else 0.0
        metrics.append(
            {
                "model": name,
                "Train MAE": round(tr_mae, 3),
                "Train RMSE": round(tr_rmse, 3),
                "Train R²": round(tr_r2, 3),
                "MAE (units/day)": round(mae, 3),
                "RMSE (units/day)": round(rmse, 3),
                "MAPE (%)": round(mape, 2),
                "R² Score": round(r2, 3),
            }
        )

    metrics_df = pd.DataFrame(metrics)

    # Check if held-out test reliability is weak
    ens_row = metrics_df[metrics_df["model"] == "Weighted Ensemble (AI Stacking)"].iloc[0]
    reliability_warning = None
    if len(test) < 7:
        reliability_warning = f"Small held-out test split ({len(test)} days); accuracy metrics carry higher variance."
    elif float(np.std(y_test)) == 0.0:
        reliability_warning = "Held-out test series has zero variance; R² is undefined/trivial."
    elif float(ens_row["R² Score"]) < 0.0:
        reliability_warning = (
            f"Negative held-out R² ({ens_row['R² Score']:.2f}) indicates weak predictability relative to the "
            "sample mean on this series; treat forecasts as exploratory estimates."
        )

    # Refit models on full feature history strictly for future forward forecasting
    X_full = features[FEATURE_COLUMNS]
    y_full = features["demand_units"]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if refit_target is None:
            for name, model in models.items():
                if name != "Weighted Ensemble (AI Stacking)":
                    model.fit(X_full, y_full)
        elif refit_target == "Weighted Ensemble (AI Stacking)":
            ensemble_model.fit(X_full, y_full)
        elif refit_target in models:
            models[refit_target].fit(X_full, y_full)

    metadata = {
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "train_range": f"{train['date'].min().strftime('%Y-%m-%d')} → {train['date'].max().strftime('%Y-%m-%d')}",
        "val_range": f"{val['date'].min().strftime('%Y-%m-%d')} → {val['date'].max().strftime('%Y-%m-%d')}",
        "test_range": f"{test['date'].min().strftime('%Y-%m-%d')} → {test['date'].max().strftime('%Y-%m-%d')}",
        "xgb_label": xgb_label,
        "is_native_xgb": is_native_xgb,
        "ensemble_weights": {k: round(v, 4) for k, v in ensemble_model.weights.items()},
        "reliability_warning": reliability_warning,
    }

    return {
        "models": models,
        "features": features,
        "train": train,
        "val": val,
        "test": test,
        "test_predictions": test_predictions,
        "train_predictions": train_predictions,
        "metrics_df": metrics_df,
        "metadata": metadata,
    }


def train_and_evaluate(group_df: pd.DataFrame) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray], pd.DataFrame]:
    """
    Trains multiple models on chronological Train/Validation/Test splits.
    Evaluates Train and Held-out Test MAE, RMSE, MAPE, and R2.
    Returns (models, features, test, test_predictions, metrics_df).
    """
    res = train_and_evaluate_detailed(group_df)
    return (
        res["models"],
        res["features"],
        res["test"],
        res["test_predictions"],
        res["metrics_df"],
    )


def recommend_best_model(metrics_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Identifies and explains the top-performing AI model from evaluation metrics.
    Excludes the naive heuristic baseline if trained ML models exist.
    """
    if metrics_df.empty:
        return {"best_model": "7-day seasonal naive", "mae": 0.0, "rmse": 0.0, "r2": 0.0, "rationale": "Default baseline heuristic."}

    candidates = metrics_df[metrics_df["model"] != "7-day seasonal naive"]
    if candidates.empty:
        candidates = metrics_df

    best_row = candidates.sort_values(["MAE (units/day)", "RMSE (units/day)"]).iloc[0]
    best_name = str(best_row["model"])
    best_mae = float(best_row["MAE (units/day)"])
    best_rmse = float(best_row["RMSE (units/day)"])
    best_r2 = float(best_row.get("R² Score", 0.0))

    rationale = f"Selected for lowest holdout MAE ({best_mae:.2f} units/day), RMSE ({best_rmse:.2f}), and highest predictive stability."
    return {
        "best_model": best_name,
        "mae": best_mae,
        "rmse": best_rmse,
        "r2": best_r2,
        "rationale": rationale,
    }


def detect_demand_anomalies(group_df: pd.DataFrame, threshold_z: float = 2.2) -> pd.DataFrame:
    """
    Detects statistical demand surges and abnormal consumption dips.
    Uses an adaptive rolling window to compute localized z-scores.
    Flags potential real-world clinical events (e.g. mass casualty, epidemic surge).
    """
    if len(group_df) < 14:
        return pd.DataFrame()

    df = group_df.sort_values("date").copy()
    rolling_mean = df["demand_units"].rolling(14, min_periods=7).mean()
    rolling_std = df["demand_units"].rolling(14, min_periods=7).std().replace(0, np.nan)

    global_std = df["demand_units"].std() or 1.0
    rolling_std = rolling_std.fillna(global_std)
    rolling_mean = rolling_mean.fillna(df["demand_units"].mean())

    z_scores = (df["demand_units"] - rolling_mean) / rolling_std
    df["z_score"] = z_scores.round(2)
    df["expected_units"] = rolling_mean.round(1)

    anomalies = df[np.abs(df["z_score"]) >= threshold_z].copy()
    if anomalies.empty:
        return pd.DataFrame()

    anomalies["Anomaly Type"] = np.where(anomalies["z_score"] > 0, "🚨 Demand Spike / Surge", "📉 Abnormal Intake Dip")
    anomalies["Severity"] = np.where(np.abs(anomalies["z_score"]) >= 3.0, "High Critical", "Moderate Warning")

    causes = []
    for _, row in anomalies.iterrows():
        if row["z_score"] >= 3.0:
            causes.append("Probable Mass-Casualty Incident / Acute Trauma / Outbreak")
        elif row["z_score"] > 0:
            causes.append("Clinical Surgical Clustered Demand / Seasonality")
        else:
            causes.append("Reporting Lag / Clinic Closure / Intake Interruption")
    anomalies["Probable Driver"] = causes

    return anomalies[["date", "blood_group", "demand_units", "expected_units", "z_score", "Anomaly Type", "Severity", "Probable Driver"]].sort_values("date", ascending=False).reset_index(drop=True)


def get_feature_importances(model: Any) -> pd.DataFrame:
    """Extracts normalized feature importance weights from fitted tree models."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        df = pd.DataFrame(
            {"Feature": FEATURE_COLUMNS, "Importance": importances}
        ).sort_values("Importance", ascending=False)
        df["Importance (%)"] = (df["Importance"] * 100).round(2)
        return df
    elif hasattr(model, "coef_"):
        coefs = np.abs(model.coef_)
        total = np.sum(coefs) if np.sum(coefs) > 0 else 1.0
        df = pd.DataFrame(
            {"Feature": FEATURE_COLUMNS, "Importance": coefs / total}
        ).sort_values("Importance", ascending=False)
        df["Importance (%)"] = (df["Importance"] * 100).round(2)
        return df
    return pd.DataFrame()


def forecast_next_days(group_df: pd.DataFrame, model: Any, horizon: int = 7) -> pd.DataFrame:
    """
    Generates multi-step recursive forecasts into the future.
    Each predicted value is iteratively appended to simulate lags for the next step.
    """
    history = group_df.sort_values("date")
    last_date = pd.to_datetime(history["date"].max())
    vals: List[float] = history["demand_units"].astype(float).tolist()
    output = []

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for step in range(1, horizon + 1):
            next_date = last_date + pd.Timedelta(days=step)
            n_vals = len(vals)
            lag_1 = vals[-1]
            lag_7 = vals[-7] if n_vals >= 7 else float(np.mean(vals))
            lag_14 = vals[-14] if n_vals >= 14 else float(np.mean(vals))
            rm_7 = float(np.mean(vals[-7:]))
            rm_14 = float(np.mean(vals[-14:]))
            step_df = pd.DataFrame(
                [[
                    next_date.dayofweek,
                    next_date.month,
                    next_date.dayofyear,
                    lag_1,
                    lag_7,
                    lag_14,
                    rm_7,
                    rm_14,
                ]],
                columns=FEATURE_COLUMNS,
            )
            pred_val = float(model.predict(step_df)[0])
            predicted = max(0, int(round(pred_val)))

            output.append({"date": next_date, "predicted_demand_units": predicted})
            vals.append(float(predicted))
    return pd.DataFrame(output)


def forecast_with_confidence_bounds(
    group_df: pd.DataFrame,
    model: Any,
    rmse: float,
    horizon: int = 7,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """
    Generates multi-step recursive forecast with analytical confidence intervals
    scaling with sqrt(step) as recursive uncertainty compounds over time.
    """
    base_forecast = forecast_next_days(group_df, model, horizon)
    confidence_z = {
        0.90: 1.645,
        0.95: 1.960,
        0.98: 2.326,
        0.99: 2.576,
    }
    z = confidence_z.get(confidence_level, 1.96)
    
    lowers = []
    uppers = []
    for step, row in enumerate(base_forecast.itertuples(), start=1):
        # Compound uncertainty over steps
        step_uncertainty = z * rmse * np.sqrt(step * 0.35 + 0.65)
        pred = row.predicted_demand_units
        lowers.append(max(0, int(round(pred - step_uncertainty))))
        uppers.append(int(round(pred + step_uncertainty)))
        
    base_forecast["lower_bound"] = lowers
    base_forecast["upper_bound"] = uppers
    return base_forecast


def forecast_naive_with_bounds(
    group_df: pd.DataFrame,
    rmse: float,
    horizon: int = 7,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """Generates 7-day seasonal naive forward forecast with analytical uncertainty intervals."""
    hist_vals = group_df.sort_values("date")["demand_units"].tolist()
    last_date = pd.to_datetime(group_df["date"].max())
    confidence_z = {0.90: 1.645, 0.95: 1.960, 0.98: 2.326, 0.99: 2.576}
    z = confidence_z.get(confidence_level, 1.96)
    rows = []
    for i in range(horizon):
        cur_date = last_date + pd.Timedelta(days=i + 1)
        val = float(hist_vals[-7 + (i % 7)] if len(hist_vals) >= 7 else (hist_vals[-1] if hist_vals else 0.0))
        pred_int = max(0, int(round(val)))
        step_uncertainty = z * rmse * np.sqrt((i + 1) * 0.35 + 0.65)
        rows.append(
            {
                "date": cur_date,
                "predicted_demand_units": pred_int,
                "lower_bound": max(0, int(round(pred_int - step_uncertainty))),
                "upper_bound": int(round(pred_int + step_uncertainty)),
            }
        )
    return pd.DataFrame(rows)


def rule_based_forecast_with_bounds(
    group_df: pd.DataFrame,
    horizon: int = 30,
    confidence_level: float = 0.95,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Transparent rule-based statistical fallback when daily history has < 30 records.
    Never fabricates ML metrics: computes actual holdout error only if >= 7 records exist,
    otherwise leaves ML accuracy metrics as None/N/A with an explicit limitation note.
    Returns (forecast_df, metrics_df, limitation_note).
    """
    clean_df = group_df.sort_values("date").copy() if not group_df.empty else pd.DataFrame(columns=["date", "demand_units"])
    if clean_df.empty:
        today = pd.Timestamp.today().normalize()
        fc = pd.DataFrame(
            [
                {
                    "date": today + pd.Timedelta(days=i + 1),
                    "predicted_demand_units": 0,
                    "lower_bound": 0,
                    "upper_bound": 0,
                }
                for i in range(horizon)
            ]
        )
        metrics = pd.DataFrame(
            [
                {
                    "model": "Rule-Based Statistical Fallback",
                    "Train MAE": None,
                    "Train RMSE": None,
                    "Train R²": None,
                    "MAE (units/day)": None,
                    "RMSE (units/day)": None,
                    "MAPE (%)": None,
                    "R² Score": None,
                }
            ]
        )
        return fc, metrics, "No historical observations found for this blood group; cannot train ML model."

    clean_df["date"] = pd.to_datetime(clean_df["date"])
    last_date = clean_df["date"].max()
    mean_val = float(clean_df["demand_units"].mean())
    std_val = float(clean_df["demand_units"].std(ddof=1)) if len(clean_df) > 1 else 0.0
    dow_means = clean_df.groupby(clean_df["date"].dt.dayofweek)["demand_units"].mean().to_dict()

    confidence_z = {0.90: 1.645, 0.95: 1.960, 0.98: 2.326, 0.99: 2.576}
    z = confidence_z.get(confidence_level, 1.96)

    rows = []
    for i in range(horizon):
        nxt = last_date + pd.Timedelta(days=i + 1)
        if len(clean_df) >= 7 and nxt.dayofweek in dow_means:
            val = 0.6 * float(dow_means[nxt.dayofweek]) + 0.4 * mean_val
        else:
            val = mean_val
        pred_int = max(0, int(round(val)))
        step_unc = z * std_val * np.sqrt((i + 1) * 0.35 + 0.65)
        rows.append(
            {
                "date": nxt,
                "predicted_demand_units": pred_int,
                "lower_bound": max(0, int(round(pred_int - step_unc))),
                "upper_bound": int(round(pred_int + step_unc)),
            }
        )
    fc_df = pd.DataFrame(rows)

    # Evaluate rule-based heuristic honestly on a chronological tail only if >= 10 observations
    if len(clean_df) >= 10:
        split = max(3, int(len(clean_df) * 0.8))
        tr = clean_df.iloc[:split]
        te = clean_df.iloc[split:]
        tr_mean = float(tr["demand_units"].mean())
        tr_pred = np.full(len(tr), tr_mean)
        te_pred = np.full(len(te), tr_mean)
        y_tr = tr["demand_units"].to_numpy(dtype=float)
        y_te = te["demand_units"].to_numpy(dtype=float)
        metrics = pd.DataFrame(
            [
                {
                    "model": "Rule-Based Statistical Fallback",
                    "Train MAE": round(float(mean_absolute_error(y_tr, tr_pred)), 3),
                    "Train RMSE": round(float(np.sqrt(mean_squared_error(y_tr, tr_pred))), 3),
                    "Train R²": round(float(r2_score(y_tr, tr_pred)), 3) if np.std(y_tr) > 0 else None,
                    "MAE (units/day)": round(float(mean_absolute_error(y_te, te_pred)), 3),
                    "RMSE (units/day)": round(float(np.sqrt(mean_squared_error(y_te, te_pred))), 3),
                    "MAPE (%)": round(calculate_mape(y_te, te_pred), 2),
                    "R² Score": round(float(r2_score(y_te, te_pred)), 3) if (len(y_te) > 1 and np.std(y_te) > 0) else None,
                }
            ]
        )
    else:
        metrics = pd.DataFrame(
            [
                {
                    "model": "Rule-Based Statistical Fallback",
                    "Train MAE": None,
                    "Train RMSE": None,
                    "Train R²": None,
                    "MAE (units/day)": None,
                    "RMSE (units/day)": None,
                    "MAPE (%)": None,
                    "R² Score": None,
                }
            ]
        )

    note = (
        f"Dataset limitation: only {len(clean_df)} daily observations available (< 30 minimum for lag-engineered ML). "
        f"Using transparent historical-mean{' + weekday' if len(clean_df) >= 7 else ''} fallback without fabricated ML accuracy."
    )
    return fc_df, metrics, note


def evaluate_all_blood_groups(demand_df: pd.DataFrame) -> pd.DataFrame:
    """
    Evaluates and compares models across all 8 blood groups simultaneously
    using chronological Train / Validation / Test splits.
    """
    groups = sorted(demand_df["blood_group"].unique())
    records = []

    for bg in groups:
        gdf = demand_df[demand_df["blood_group"] == bg].copy()
        if len(make_features(gdf)) < 15:
            continue
        _, _, _, _, metrics = train_and_evaluate(gdf)

        row = {"Blood Group": bg}
        for _, mrow in metrics.iterrows():
            mname = mrow["model"]
            row[f"{mname} MAE"] = mrow["MAE (units/day)"]
            row[f"{mname} RMSE"] = mrow["RMSE (units/day)"]
            row[f"{mname} R²"] = mrow["R² Score"]

        ml_models = [m for m in metrics["model"] if m != "7-day seasonal naive"]
        ml_metrics = metrics[metrics["model"].isin(ml_models)]
        best_model = ml_metrics.sort_values(["MAE (units/day)", "RMSE (units/day)"]).iloc[0]["model"]
        row["Best Model"] = best_model
        records.append(row)

    return pd.DataFrame(records)


def compute_stock_risk_status(
    current_stock: int, safety_stock: int, reorder_point: int, forecast_demand: int
) -> Dict[str, str]:
    """
    Computes 3-tier stock risk classification matching Review 0 Slides 9 & 12:
    - 'Critical': current_stock <= safety_stock or current_stock < forecast_demand
    - 'Low': current_stock <= reorder_point
    - 'Normal': current_stock > reorder_point
    """
    if current_stock <= 0 or current_stock <= safety_stock or current_stock < forecast_demand:
        return {
            "level": "Critical",
            "badge": "🚨 Critical Deficit",
            "css_class": "badge-danger",
            "description": "Immediate stockout risk. Urgent donation campaign required.",
        }
    elif current_stock <= reorder_point:
        return {
            "level": "Low",
            "badge": "⚠️ Low Stock Warning",
            "css_class": "badge-warning",
            "description": "Below Reorder Point. Schedule donor blood drive.",
        }
    else:
        return {
            "level": "Normal",
            "badge": "✅ Normal Buffer",
            "css_class": "badge-healthy",
            "description": "Stock adequately meets demand and buffer targets.",
        }


def compute_key_group_forecasts(
    demand_df: pd.DataFrame, horizon: int = 7, model_name: str = "Weighted Ensemble (AI Stacking)"
) -> Dict[str, int]:
    """
    Computes forecasted demand for the 4 key representative blood groups
    (A+, B+, O-, AB+) using the EXACT same canonical training and forecasting pipeline
    as the main dashboard so every widget displays identical predictions.
    """
    key_groups = ["A+", "B+", "O-", "AB+"]
    results = {}
    for bg in key_groups:
        gdf = demand_df[demand_df["blood_group"] == bg].sort_values("date").copy()
        if gdf.empty:
            results[bg] = 0
            continue
        try:
            models, _, _, _, metrics_df = train_and_evaluate(gdf)
            chosen_name = model_name if model_name in models or model_name == "7-day seasonal naive" else "Weighted Ensemble (AI Stacking)"
            if chosen_name == "7-day seasonal naive":
                rmse_val = float(metrics_df.set_index("model").loc["7-day seasonal naive", "RMSE (units/day)"])
                fc = forecast_naive_with_bounds(gdf, rmse=rmse_val, horizon=horizon)
            else:
                fc = forecast_next_days(gdf, models[chosen_name], horizon=horizon)
            results[bg] = int(fc["predicted_demand_units"].sum())
        except Exception:
            fc, _, _ = rule_based_forecast_with_bounds(gdf, horizon=horizon)
            results[bg] = int(fc["predicted_demand_units"].sum())
    return results

