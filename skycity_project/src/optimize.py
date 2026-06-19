"""
optimize.py
------------
Prescriptive Optimization Layer.

For a given restaurant, searches over feasible channel-mix / cost
combinations to find the profit-maximizing strategy, and computes the
KPIs requested in the project brief:

  - Predicted Net Profit
  - Profit Sensitivity Index
  - Channel Mix Efficiency Score
  - Break-Even Commission Rate
  - Optimization Uplift (%)

Run as a script for a demo:
    python src/optimize.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

sys.path.append(os.path.dirname(__file__))
from scenario_simulation import analytical_profit, load_artifacts, predict_profit_ml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def optimize_channel_mix(model, feature_cols, base_row, commission_bounds=(0.15, 0.35),
                          delivery_cost_bounds=(0.5, 6.0), use_ml=True):
    """Find the share mix (InStore/UE/DD/SD) + commission + delivery cost
    that maximizes predicted net profit, subject to:
        InStoreShare in [0.03, 0.55] (observed historical range)
        UE_share, DD_share, SD_share >= 0 and sum to 1 (they describe how
            DELIVERY orders split across the three delivery channels)
        commission within [commission_bounds]
        delivery cost within [delivery_cost_bounds]

    Uses differential evolution (derivative-free) rather than a gradient
    method: the best model is a tree ensemble (Gradient Boosting / Random
    Forest), whose prediction surface is a step function with ~zero
    gradient almost everywhere, so gradient-based solvers (e.g. SLSQP) get
    stuck immediately at the starting point.
    """

    def decode(x):
        """x = [InStoreShare, ue_raw, dd_raw, CommissionRate, DeliveryCostPerOrder].
        ue_raw/dd_raw in [0,1] are converted to a valid UE/DD/SD simplex via
        sequential splitting, which keeps every point in the search space
        automatically feasible (no extra equality constraint needed)."""
        in_store_share, ue_raw, dd_raw, commission, delivery_cost = x
        ue_share = ue_raw
        dd_share = (1 - ue_raw) * dd_raw
        sd_share = 1 - ue_share - dd_share
        return in_store_share, ue_share, dd_share, sd_share, commission, delivery_cost

    def predict(x):
        in_store_share, ue_share, dd_share, sd_share, commission, delivery_cost = decode(x)
        overrides = {
            "InStoreShare": in_store_share, "UE_share": ue_share,
            "DD_share": dd_share, "SD_share": sd_share,
            "CommissionRate": commission, "DeliveryCostPerOrder": delivery_cost,
        }
        if use_ml:
            return predict_profit_ml(model, feature_cols, base_row, overrides)
        return analytical_profit(base_row, overrides)["TotalNetProfit"]

    def neg_profit(x):
        return -predict(x)

    base_total_delivery = base_row["UE_share"] + base_row["DD_share"] + base_row["SD_share"]
    x0 = np.array([
        base_row["InStoreShare"],
        base_row["UE_share"] / base_total_delivery,
        base_row["DD_share"] / (base_total_delivery - base_row["UE_share"]) if (base_total_delivery - base_row["UE_share"]) > 0 else 0.5,
        base_row["CommissionRate"], base_row["DeliveryCostPerOrder"],
    ])

    bounds = [(0.03, 0.55), (0, 1), (0, 1), commission_bounds, delivery_cost_bounds]

    result = differential_evolution(
        neg_profit, bounds, seed=42, maxiter=80, popsize=20, tol=1e-7,
        mutation=(0.5, 1.5), recombination=0.7, polish=True,
    )

    best_x = result.x
    in_store_share, ue_share, dd_share, sd_share, commission, delivery_cost = decode(best_x)
    best_profit = predict(best_x)
    base_profit = predict(x0)

    return {
        "baseline": {
            "InStoreShare": round(base_row["InStoreShare"], 3), "UE_share": round(base_row["UE_share"], 3),
            "DD_share": round(base_row["DD_share"], 3), "SD_share": round(base_row["SD_share"], 3),
            "CommissionRate": round(base_row["CommissionRate"], 3),
            "DeliveryCostPerOrder": round(base_row["DeliveryCostPerOrder"], 3),
            "PredictedNetProfit": round(base_profit, 2),
        },
        "optimized": {
            "InStoreShare": round(in_store_share, 3), "UE_share": round(ue_share, 3),
            "DD_share": round(dd_share, 3), "SD_share": round(sd_share, 3),
            "CommissionRate": round(commission, 3), "DeliveryCostPerOrder": round(delivery_cost, 3),
            "PredictedNetProfit": round(best_profit, 2),
        },
        "OptimizationUpliftPct": round((best_profit - base_profit) / abs(base_profit) * 100, 2) if base_profit else None,
    }


def break_even_commission_rate(base_row, target_channel="UberEats", commission_grid=None):
    """The commission rate at which the target aggregator channel's net
    profit hits zero -- a useful negotiation benchmark."""
    if commission_grid is None:
        commission_grid = np.round(np.arange(0.05, 0.61, 0.01), 2)

    share_key = "UE_share" if target_channel == "UberEats" else "DD_share"
    rows = []
    for c in commission_grid:
        result = analytical_profit(base_row, {"CommissionRate": c})
        profit_key = "UberEatsNetProfit" if target_channel == "UberEats" else "DoorDashNetProfit"
        rows.append({"CommissionRate": c, "ChannelNetProfit": result[profit_key]})
    df = pd.DataFrame(rows)
    # first commission rate where channel profit crosses below 0
    negative = df[df["ChannelNetProfit"] <= 0]
    breakeven = negative["CommissionRate"].min() if not negative.empty else None
    return breakeven, df


def channel_mix_efficiency_score(base_row):
    """Profit generated per percentage point of order share, per channel
    -- i.e. which channel gives the most 'bang per share-point'."""
    result = analytical_profit(base_row, {})
    shares = {
        "InStore": base_row["InStoreShare"], "UberEats": base_row["UE_share"],
        "DoorDash": base_row["DD_share"], "SelfDelivery": base_row["SD_share"],
    }
    profits = {
        "InStore": result["InStoreNetProfit"], "UberEats": result["UberEatsNetProfit"],
        "DoorDash": result["DoorDashNetProfit"], "SelfDelivery": result["SelfDeliveryNetProfit"],
    }
    scores = {}
    for ch in shares:
        scores[ch] = round(profits[ch] / shares[ch], 2) if shares[ch] > 0 else None
    return scores


def profit_sensitivity_index(model, feature_cols, base_row):
    """Aggregate sensitivity: average absolute % change in predicted profit
    from a +/-10% perturbation across all decision variables. Higher = more
    cost-vulnerable / volatile strategy."""
    decision_vars = [
        "InStoreShare", "UE_share", "DD_share", "SD_share",
        "CommissionRate", "DeliveryCostPerOrder", "DeliveryRadiusKM", "GrowthFactor",
    ]
    base_profit = predict_profit_ml(model, feature_cols, base_row, {})
    deltas = []
    for var in decision_vars:
        up = predict_profit_ml(model, feature_cols, base_row, {var: base_row[var] * 1.10})
        down = predict_profit_ml(model, feature_cols, base_row, {var: base_row[var] * 0.90})
        avg_pct = (abs(up - base_profit) + abs(down - base_profit)) / 2 / abs(base_profit) * 100 if base_profit else 0
        deltas.append(avg_pct)
    return round(float(np.mean(deltas)), 2)


if __name__ == "__main__":
    model, feature_cols, df = load_artifacts()
    sample = df.iloc[0]
    print(f"Restaurant: {sample['RestaurantName']}\n")

    opt = optimize_channel_mix(model, feature_cols, sample)
    print("=== Channel Mix Optimization ===")
    print("Baseline :", opt["baseline"])
    print("Optimized:", opt["optimized"])
    print(f"Optimization Uplift: {opt['OptimizationUpliftPct']}%\n")

    be, _ = break_even_commission_rate(sample, "UberEats")
    print(f"=== Break-Even Commission Rate (Uber Eats) ===\n{be}\n")

    eff = channel_mix_efficiency_score(sample)
    print(f"=== Channel Mix Efficiency Score ($ profit per share-point) ===\n{eff}\n")

    psi = profit_sensitivity_index(model, feature_cols, sample)
    print(f"=== Profit Sensitivity Index ===\n{psi}% avg swing per +/-10% input change")
