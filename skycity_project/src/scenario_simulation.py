"""
scenario_simulation.py
------------------------
Scenario Simulation Engine.

Lets you take a real (or hypothetical) restaurant's baseline profile and
ask "what if" questions, e.g.:
    - What happens if Uber Eats share increases by 10%?
    - At what point does self-delivery become more profitable?
    - How sensitive is net profit to commission / delivery-radius changes?

Two layers of prediction are provided:
  1. ML layer  -- the trained GradientBoosting/RandomForest model (captures
                  non-linear, learned relationships in the historical data).
  2. Analytical layer -- a transparent formula-based recompute of profit
                  from first principles (Revenue x Share - COGS - OPEX -
                  Commission - DeliveryCost), useful as a sanity check and
                  for scenarios that go beyond the range seen in training data.

Run as a script for a demo:
    python src/scenario_simulation.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(__file__))
from feature_engineering import CATEGORICAL_COLS, FEATURE_COLUMNS_NUMERIC, add_engineered_features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
DATA_PATH = os.path.join(ROOT, "data", "restaurants.csv")


def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
    feature_cols = pd.read_json(os.path.join(MODELS_DIR, "feature_columns.json"), typ="series").tolist()
    df = pd.read_csv(DATA_PATH)
    return model, feature_cols, df


def _normalize_shares(row, overrides):
    """In this dataset, InStoreShare is an independent metric (share of ALL
    orders that are walk-in, 0-1), while UE_share/DD_share/SD_share form
    their own simplex describing how DELIVERY orders split across the three
    delivery channels (they always sum to 1). Re-normalize only the latter
    group when a scenario changes one of them, and clip InStoreShare to
    [0, 1] independently."""
    delivery_keys = ["UE_share", "DD_share", "SD_share"]
    if any(k in overrides for k in delivery_keys):
        total = sum(row[k] for k in delivery_keys)
        if total > 0:
            for k in delivery_keys:
                row[k] = row[k] / total
    if "InStoreShare" in overrides:
        row["InStoreShare"] = min(max(row["InStoreShare"], 0.0), 1.0)
    return row


def _build_feature_row(base_row: pd.Series, overrides: dict, feature_cols: list) -> pd.DataFrame:
    """Apply scenario overrides to a baseline restaurant row, re-engineer
    features, and return a single-row DataFrame matching the model schema."""
    row = base_row.copy()
    for k, v in overrides.items():
        row[k] = v
    row = _normalize_shares(row, overrides)

    row_df = pd.DataFrame([row])
    row_df = add_engineered_features(row_df)
    row_df_enc = pd.get_dummies(row_df, columns=CATEGORICAL_COLS, drop_first=False)

    for col in feature_cols:
        if col not in row_df_enc.columns:
            row_df_enc[col] = 0
    return row_df_enc[feature_cols]


def predict_profit_ml(model, feature_cols, base_row: pd.Series, overrides: dict = None) -> float:
    overrides = overrides or {}
    X_row = _build_feature_row(base_row, overrides, feature_cols)
    return float(model.predict(X_row)[0])


def analytical_profit(base_row: pd.Series, overrides: dict = None) -> dict:
    """Transparent, formula-based profit recompute -- useful for extreme
    'what-if' scenarios outside the training data range, and as an
    interpretability check against the ML prediction."""
    overrides = overrides or {}
    row = base_row.copy()
    for k, v in overrides.items():
        row[k] = v
    row = _normalize_shares(row, overrides)

    growth_orders = row["MonthlyOrders"] * row["GrowthFactor"]
    total_revenue_base = (
        row["InStoreRevenue"] + row["UberEatsRevenue"] + row["DoorDashRevenue"] + row["SelfDeliveryRevenue"]
    )
    aov = total_revenue_base / row["MonthlyOrders"] if row["MonthlyOrders"] else row["AOV"]

    revenue = growth_orders * aov
    # InStoreShare is the share of ALL orders that are walk-in; the
    # remaining (delivery) revenue splits across UE/DD/SD by their own
    # shares, which always sum to 1.
    in_store_rev = revenue * row["InStoreShare"]
    delivery_rev = revenue * (1 - row["InStoreShare"])
    ue_rev = delivery_rev * row["UE_share"]
    dd_rev = delivery_rev * row["DD_share"]
    sd_rev = delivery_rev * row["SD_share"]

    cogs_rate, opex_rate = row["COGSRate"], row["OPEXRate"]
    commission = row["CommissionRate"]
    delivery_cost_per_order = row["DeliveryCostPerOrder"]
    sd_orders = growth_orders * row["SD_share"]

    in_store_profit = in_store_rev * (1 - cogs_rate - opex_rate)
    ue_profit = ue_rev * (1 - cogs_rate - opex_rate - commission)
    dd_profit = dd_rev * (1 - cogs_rate - opex_rate - commission)
    sd_profit = sd_rev * (1 - cogs_rate - opex_rate) - sd_orders * delivery_cost_per_order

    total_profit = in_store_profit + ue_profit + dd_profit + sd_profit
    return {
        "TotalRevenue": round(revenue, 2),
        "InStoreNetProfit": round(in_store_profit, 2),
        "UberEatsNetProfit": round(ue_profit, 2),
        "DoorDashNetProfit": round(dd_profit, 2),
        "SelfDeliveryNetProfit": round(sd_profit, 2),
        "TotalNetProfit": round(total_profit, 2),
        "NetProfitPerOrder": round(total_profit / growth_orders, 4) if growth_orders else 0,
    }


def breakeven_self_delivery_share(model, feature_cols, base_row, sd_share_grid=None):
    """At what self-delivery share does self-delivery profit overtake
    relying on (the more expensive) aggregator channel -- scanned via the
    analytical engine across a grid of SD_share values (UE_share absorbs
    the change)."""
    if sd_share_grid is None:
        sd_share_grid = np.round(np.arange(0.0, 0.61, 0.05), 2)
    rows = []
    for sd in sd_share_grid:
        ue_new = max(base_row["UE_share"] - sd, 0)
        result = analytical_profit(base_row, {"SD_share": sd, "UE_share": ue_new})
        rows.append({"SD_share": sd, "UE_share_implied": round(ue_new, 2), **result})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    model, feature_cols, df = load_artifacts()
    sample = df.iloc[0]
    print(f"Baseline restaurant: {sample['RestaurantName']} ({sample['CuisineType']}, {sample['Subregion']})")
    print(f"  Baseline TotalNetProfit (actual): {sample['InStoreNetProfit']+sample['UberEatsNetProfit']+sample['DoorDashNetProfit']+sample['SelfDeliveryNetProfit']:.2f}")

    base_ml = predict_profit_ml(model, feature_cols, sample, {})
    print(f"  Baseline ML prediction:           {base_ml:.2f}")

    print("\nScenario: Uber Eats share +10 percentage points (taken from In-Store share)")
    scenario_ml = predict_profit_ml(model, feature_cols, sample, {
        "UE_share": sample["UE_share"] + 0.10,
        "InStoreShare": sample["InStoreShare"] - 0.10,
    })
    print(f"  ML prediction:           {scenario_ml:.2f}  (change: {scenario_ml-base_ml:+.2f})")
    analytic = analytical_profit(sample, {
        "UE_share": sample["UE_share"] + 0.10,
        "InStoreShare": sample["InStoreShare"] - 0.10,
    })
    print(f"  Analytical recompute:    {analytic['TotalNetProfit']:.2f}")

    print("\nSelf-delivery share break-even scan (UE_share absorbs the change):")
    print(breakeven_self_delivery_share(model, feature_cols, sample).to_string(index=False))
