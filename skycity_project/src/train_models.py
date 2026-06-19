"""
train_models.py
-----------------
End-to-end training pipeline for SkyCity Auckland Restaurants & Bars.

Trains baseline + advanced regression models to predict Total Monthly Net
Profit from channel-mix and cost decision variables, evaluates them, and
saves the best model + metadata for use by the scenario simulation engine
and the Streamlit dashboard.

Run:
    python src/train_models.py
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(__file__))
from feature_engineering import (
    CATEGORICAL_COLS,
    FEATURE_COLUMNS_NUMERIC,
    add_engineered_features,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "restaurants.csv")
MODELS_DIR = os.path.join(ROOT, "models")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")

TARGET = "TotalNetProfit"


def load_and_prepare():
    df = pd.read_csv(DATA_PATH)
    df = add_engineered_features(df)

    # outlier handling: clip extreme net-profit-per-order cases (1st/99th pct)
    lo, hi = df[TARGET].quantile([0.01, 0.99])
    df["_is_outlier"] = ~df[TARGET].between(lo, hi)

    df_model = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)
    cat_dummy_cols = [c for c in df_model.columns if any(c.startswith(p + "_") for p in CATEGORICAL_COLS)]
    feature_cols = FEATURE_COLUMNS_NUMERIC + cat_dummy_cols

    X = df_model[feature_cols].copy()
    y = df_model[TARGET].copy()

    return df, X, y, feature_cols


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    return {"model": name, "RMSE": round(rmse, 2), "MAE": round(mae, 2), "R2": round(r2, 4)}


def sensitivity_scores(model, feature_cols, X):
    """Simple +/-10% perturbation sensitivity for each decision variable
    (averaged absolute % change in predicted profit across the dataset)."""
    decision_vars = [
        "InStoreShare", "UE_share", "DD_share", "SD_share",
        "CommissionRate", "DeliveryCostPerOrder", "DeliveryRadiusKM", "GrowthFactor",
    ]
    base_pred = model.predict(X)
    base_pred_safe = np.where(base_pred == 0, 1e-6, base_pred)
    scores = {}
    for var in decision_vars:
        if var not in feature_cols:
            continue
        X_up = X.copy()
        X_up[var] = X_up[var] * 1.10
        pred_up = model.predict(X_up)
        pct_change = np.abs((pred_up - base_pred) / np.abs(base_pred_safe))
        scores[var] = round(float(np.mean(pct_change)) * 100, 2)  # % change in profit per +10% input
    return dict(sorted(scores.items(), key=lambda kv: -kv[1]))


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    df, X, y, feature_cols = load_and_prepare()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    # Optional: XGBoost if available in the environment
    try:
        from xgboost import XGBRegressor
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42, verbosity=0
        )
    except ImportError:
        print("xgboost not installed -- skipping (optional extension).")

    results = []
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        results.append(evaluate(name, model, X_test, y_test))

    results_df = pd.DataFrame(results).sort_values("RMSE")
    print("\n=== Model comparison (test set) ===")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name}")

    sens = sensitivity_scores(best_model, feature_cols, X_test)
    print("\n=== Sensitivity (avg % profit change per +10% input) ===")
    for k, v in sens.items():
        print(f"  {k:>22s}: {v:+.2f}%")

    # Persist artifacts
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.joblib"))
    joblib.dump(fitted, os.path.join(MODELS_DIR, "all_models.joblib"))
    with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)

    metrics = {
        "comparison": results_df.to_dict(orient="records"),
        "best_model": best_name,
        "sensitivity_pct_profit_change_per_10pct_input": sens,
        "n_rows": len(df),
        "n_features": len(feature_cols),
        "target": TARGET,
    }
    with open(os.path.join(OUTPUTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved best model -> {MODELS_DIR}/best_model.joblib")
    print(f"Saved metrics    -> {OUTPUTS_DIR}/metrics.json")


if __name__ == "__main__":
    main()
