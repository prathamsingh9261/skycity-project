"""
feature_engineering.py
-----------------------
Shared feature-engineering logic for the SkyCity Auckland Restaurants & Bars
profit modeling project. Used by both the training pipeline and the
Streamlit "what-if" dashboard, so predictions stay consistent everywhere.
"""

import numpy as np
import pandas as pd

CATEGORICAL_COLS = ["CuisineType", "Segment", "Subregion"]

# Raw decision / driver variables that the business can actually change
DECISION_VARS = [
    "InStoreShare", "UE_share", "DD_share", "SD_share",
    "CommissionRate", "DeliveryCostPerOrder", "DeliveryRadiusKM", "GrowthFactor",
]

NUMERIC_BASE_COLS = [
    "GrowthFactor", "AOV", "MonthlyOrders",
    "COGSRate", "OPEXRate", "CommissionRate",
    "DeliveryRadiusKM", "DeliveryCostPerOrder",
    "InStoreShare", "UE_share", "DD_share", "SD_share",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add total revenue/profit, ratios, interaction terms and per-order metrics."""
    df = df.copy()

    # --- Totals -----------------------------------------------------------
    df["TotalRevenue"] = (
        df["InStoreRevenue"] + df["UberEatsRevenue"]
        + df["DoorDashRevenue"] + df["SelfDeliveryRevenue"]
    )
    df["TotalNetProfit"] = (
        df["InStoreNetProfit"] + df["UberEatsNetProfit"]
        + df["DoorDashNetProfit"] + df["SelfDeliveryNetProfit"]
    )
    df["NetProfitPerOrder"] = df["TotalNetProfit"] / df["MonthlyOrders"].replace(0, np.nan)
    df["NetProfitPerOrder"] = df["NetProfitPerOrder"].fillna(0)

    # --- Channel revenue ratios --------------------------------------------
    safe_total_rev = df["TotalRevenue"].replace(0, np.nan)
    df["InStoreRevenueRatio"] = (df["InStoreRevenue"] / safe_total_rev).fillna(0)
    df["UberEatsRevenueRatio"] = (df["UberEatsRevenue"] / safe_total_rev).fillna(0)
    df["DoorDashRevenueRatio"] = (df["DoorDashRevenue"] / safe_total_rev).fillna(0)
    df["SelfDeliveryRevenueRatio"] = (df["SelfDeliveryRevenue"] / safe_total_rev).fillna(0)

    # --- Cost-to-revenue ratios --------------------------------------------
    df["TotalCost"] = df["TotalRevenue"] - df["TotalNetProfit"]
    df["CostToRevenueRatio"] = (df["TotalCost"] / safe_total_rev).fillna(0)
    df["SD_CostToRevenueRatio"] = (
        df["SD_DeliveryTotalCost"] / df["SelfDeliveryRevenue"].replace(0, np.nan)
    ).fillna(0)

    # --- Interaction terms (explicitly requested in project brief) --------
    df["Commission_x_UEshare"] = df["CommissionRate"] * df["UE_share"]
    df["DeliveryCost_x_SDshare"] = df["DeliveryCostPerOrder"] * df["SD_share"]
    df["Commission_x_DDshare"] = df["CommissionRate"] * df["DD_share"]

    # --- Growth-adjusted demand --------------------------------------------
    df["GrowthAdjustedOrders"] = df["MonthlyOrders"] * df["GrowthFactor"]
    df["GrowthAdjustedRevenue"] = df["TotalRevenue"] * df["GrowthFactor"]

    # --- Channel-level margin (profit per $ of revenue per channel) -------
    df["InStoreMargin"] = (df["InStoreNetProfit"] / df["InStoreRevenue"].replace(0, np.nan)).fillna(0)
    df["UberEatsMargin"] = (df["UberEatsNetProfit"] / df["UberEatsRevenue"].replace(0, np.nan)).fillna(0)
    df["DoorDashMargin"] = (df["DoorDashNetProfit"] / df["DoorDashRevenue"].replace(0, np.nan)).fillna(0)
    df["SelfDeliveryMargin"] = (df["SelfDeliveryNetProfit"] / df["SelfDeliveryRevenue"].replace(0, np.nan)).fillna(0)

    return df


def encode_categoricals(df: pd.DataFrame, encoders: dict = None, fit: bool = True):
    """One-hot encode CuisineType / Segment / Subregion.

    If `fit` is True, builds and returns the column list used (so the same
    dummy columns can be reproduced later for new/unseen scenario rows).
    """
    df_enc = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)
    if fit:
        return df_enc
    else:
        # align columns to the training-time schema (for scenario simulation)
        for col in encoders:
            if col not in df_enc.columns:
                df_enc[col] = 0
        extra = [c for c in df_enc.columns if c not in encoders and c.split("_")[0] not in NUMERIC_BASE_COLS]
        df_enc = df_enc[encoders]
        return df_enc


FEATURE_COLUMNS_NUMERIC = [
    "GrowthFactor", "AOV", "MonthlyOrders",
    "COGSRate", "OPEXRate", "CommissionRate",
    "DeliveryRadiusKM", "DeliveryCostPerOrder",
    "InStoreShare", "UE_share", "DD_share", "SD_share",
    "Commission_x_UEshare", "DeliveryCost_x_SDshare", "Commission_x_DDshare",
    "GrowthAdjustedOrders",
]
