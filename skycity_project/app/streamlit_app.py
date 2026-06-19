"""
streamlit_app.py
------------------
SkyCity Auckland Restaurants & Bars -- Profit Prediction & Optimization
Dashboard.

Run:
    streamlit run app/streamlit_app.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from optimize import (
    break_even_commission_rate,
    channel_mix_efficiency_score,
    optimize_channel_mix,
    profit_sensitivity_index,
)
from scenario_simulation import analytical_profit, breakeven_self_delivery_share, predict_profit_ml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "restaurants.csv")
MODELS_DIR = os.path.join(ROOT, "models")

st.set_page_config(page_title="SkyCity Profit Optimizer", layout="wide", page_icon="🍽️")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
    feature_cols = pd.read_json(os.path.join(MODELS_DIR, "feature_columns.json"), typ="series").tolist()
    return model, feature_cols


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


model, feature_cols = load_artifacts()
df = load_data()

st.title("🍽️ SkyCity Auckland — Multi-Channel Profit Predictor & Optimizer")
st.caption(
    "Predictive modeling + scenario simulation + prescriptive optimization for "
    "restaurant channel-mix and delivery-cost decisions."
)

# ---------------------------------------------------------------------------
# Sidebar: restaurant selector + decision-variable sliders
# ---------------------------------------------------------------------------
st.sidebar.header("1. Select a restaurant")
restaurant_name = st.sidebar.selectbox("Restaurant", sorted(df["RestaurantName"].unique()))
base_row = df[df["RestaurantName"] == restaurant_name].iloc[0]

st.sidebar.markdown(f"**Cuisine:** {base_row['CuisineType']}  \n**Segment:** {base_row['Segment']}  \n**Subregion:** {base_row['Subregion']}")

st.sidebar.header("2. What-if channel mix & costs")
in_store_share = st.sidebar.slider("In-Store Share (% of all orders)", 0.0, 0.6, float(base_row["InStoreShare"]), 0.01)
ue_share = st.sidebar.slider("Uber Eats share of delivery orders", 0.0, 1.0, float(base_row["UE_share"]), 0.01)
dd_share = st.sidebar.slider("DoorDash share of delivery orders", 0.0, max(1 - ue_share, 0.0), float(min(base_row["DD_share"], 1 - ue_share)), 0.01)
sd_share = max(1 - ue_share - dd_share, 0.0)
st.sidebar.markdown(f"**Self-Delivery share (implied):** {sd_share:.2f}")

commission_rate = st.sidebar.slider("Aggregator commission rate", 0.10, 0.45, float(base_row["CommissionRate"]), 0.01)
delivery_cost = st.sidebar.slider("Self-delivery cost per order ($)", 0.3, 7.0, float(base_row["DeliveryCostPerOrder"]), 0.1)
delivery_radius = st.sidebar.slider("Delivery radius (km)", 2, 20, int(base_row["DeliveryRadiusKM"]))
growth_factor = st.sidebar.slider("Growth factor (month-over-month)", 0.95, 1.10, float(base_row["GrowthFactor"]), 0.01)

overrides = {
    "InStoreShare": in_store_share, "UE_share": ue_share, "DD_share": dd_share, "SD_share": sd_share,
    "CommissionRate": commission_rate, "DeliveryCostPerOrder": delivery_cost,
    "DeliveryRadiusKM": delivery_radius, "GrowthFactor": growth_factor,
}

# ---------------------------------------------------------------------------
# Core predictions
# ---------------------------------------------------------------------------
base_actual_profit = (
    base_row["InStoreNetProfit"] + base_row["UberEatsNetProfit"]
    + base_row["DoorDashNetProfit"] + base_row["SelfDeliveryNetProfit"]
)
ml_baseline = predict_profit_ml(model, feature_cols, base_row, {})
ml_scenario = predict_profit_ml(model, feature_cols, base_row, overrides)
analytic_scenario = analytical_profit(base_row, overrides)

st.subheader("📊 Profit Prediction Dashboard")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Historical Actual Profit", f"${base_actual_profit:,.0f}")
c2.metric("ML Baseline Prediction", f"${ml_baseline:,.0f}")
c3.metric("ML Scenario Prediction", f"${ml_scenario:,.0f}", delta=f"{ml_scenario - ml_baseline:,.0f}")
c4.metric("Analytical Scenario Recompute", f"${analytic_scenario['TotalNetProfit']:,.0f}")

st.caption(
    "ML prediction = trained model (captures learned non-linear patterns). "
    "Analytical recompute = transparent formula-based profit (Revenue × Share − COGS − OPEX − Commission/DeliveryCost), "
    "shown as a cross-check, especially useful for scenarios far outside the historical data range."
)

# Channel breakdown bar chart
st.markdown("#### Channel-level net profit breakdown (analytical, scenario)")
channels = ["In-Store", "Uber Eats", "DoorDash", "Self-Delivery"]
values = [
    analytic_scenario["InStoreNetProfit"], analytic_scenario["UberEatsNetProfit"],
    analytic_scenario["DoorDashNetProfit"], analytic_scenario["SelfDeliveryNetProfit"],
]
fig = go.Figure(go.Bar(x=channels, y=values, marker_color=["#4575b4", "#d6604d", "#fdae61", "#41ab5d"]))
fig.update_layout(yaxis_title="Net Profit ($)", height=350, margin=dict(t=10, b=10))
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Cost sensitivity visualizations
# ---------------------------------------------------------------------------
st.subheader("📈 Cost Sensitivity Analysis")
tab1, tab2 = st.tabs(["Commission rate sensitivity", "Self-delivery share sweep"])

with tab1:
    be_rate, comm_df = break_even_commission_rate(base_row, "UberEats")
    fig2 = go.Figure(go.Scatter(x=comm_df["CommissionRate"], y=comm_df["ChannelNetProfit"], mode="lines+markers"))
    fig2.add_hline(y=0, line_dash="dash", line_color="red")
    fig2.update_layout(
        xaxis_title="Commission Rate", yaxis_title="Uber Eats Net Profit ($)", height=400, margin=dict(t=10),
    )
    st.plotly_chart(fig2, use_container_width=True)
    if be_rate:
        st.info(f"**Break-even commission rate (Uber Eats):** {be_rate:.0%} — above this, Uber Eats orders become loss-making for this restaurant.")

with tab2:
    sd_df = breakeven_self_delivery_share(model, feature_cols, base_row)
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=sd_df["SD_share"], y=sd_df["TotalNetProfit"], mode="lines+markers", name="Total Net Profit"))
    fig3.update_layout(xaxis_title="Self-Delivery Share", yaxis_title="Total Net Profit ($)", height=400, margin=dict(t=10))
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("Shows how shifting delivery volume from Uber Eats into self-delivery affects total profit, holding all else constant.")

# ---------------------------------------------------------------------------
# Optimization recommendation panel
# ---------------------------------------------------------------------------
st.subheader("🎯 Optimization Recommendation Panel")
if st.button("Run profit-maximizing optimization for this restaurant"):
    with st.spinner("Searching for the profit-maximizing channel mix..."):
        opt = optimize_channel_mix(model, feature_cols, base_row)
        psi = profit_sensitivity_index(model, feature_cols, base_row)
        eff = channel_mix_efficiency_score(base_row)

    colA, colB = st.columns(2)
    with colA:
        st.markdown("**Baseline strategy**")
        st.json(opt["baseline"])
    with colB:
        st.markdown("**Optimized strategy**")
        st.json(opt["optimized"])

    st.success(f"**Optimization Uplift:** {opt['OptimizationUpliftPct']:+.2f}% vs. current strategy")

    k1, k2 = st.columns(2)
    k1.metric("Profit Sensitivity Index", f"{psi}%", help="Average % swing in predicted profit per ±10% change in any decision variable. Higher = more cost-vulnerable.")
    k2.write("**Channel Mix Efficiency Score** ($ profit per share-point):")
    k2.json(eff)

st.divider()
st.caption(
    "Models: Linear Regression (baseline), Random Forest, Gradient Boosting (+ optional XGBoost). "
    "Best model selected automatically by lowest RMSE on a held-out test set. "
    "Built for SkyCity Auckland Restaurants & Bars — Unified Mentor project."
)
