"""
generate_plots.py
-------------------
Generates the EDA + model-diagnostic plots referenced in the research
paper. Run after train_models.py.

    python src/generate_plots.py
"""

import os
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.append(os.path.dirname(__file__))
from feature_engineering import add_engineered_features
from train_models import load_and_prepare

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR = os.path.join(ROOT, "outputs", "plots")
MODELS_DIR = os.path.join(ROOT, "models")

sns.set_theme(style="whitegrid", font_scale=0.95)


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    df, X, y, feature_cols = load_and_prepare()

    # 1. Net profit distribution by cuisine type
    fig, ax = plt.subplots(figsize=(9, 5))
    order = df.groupby("CuisineType")["TotalNetProfit"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="CuisineType", y="TotalNetProfit", order=order, ax=ax, palette="viridis")
    ax.set_title("Total Net Profit Distribution by Cuisine Type")
    ax.set_ylabel("Total Monthly Net Profit ($)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "01_profit_by_cuisine.png"), dpi=140)
    plt.close(fig)

    # 2. Revenue mix by channel (stacked bar, averages by segment)
    rev_cols = ["InStoreRevenue", "UberEatsRevenue", "DoorDashRevenue", "SelfDeliveryRevenue"]
    seg_avg = df.groupby("Segment")[rev_cols].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    seg_avg.plot(kind="bar", stacked=True, ax=ax, colormap="tab20c")
    ax.set_title("Average Channel Revenue Mix by Business Segment")
    ax.set_ylabel("Average Monthly Revenue ($)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "02_revenue_mix_by_segment.png"), dpi=140)
    plt.close(fig)

    # 3. Correlation heatmap of key drivers and profit
    corr_cols = [
        "TotalNetProfit", "NetProfitPerOrder", "InStoreShare", "UE_share", "DD_share", "SD_share",
        "CommissionRate", "DeliveryCostPerOrder", "DeliveryRadiusKM", "COGSRate", "OPEXRate", "GrowthFactor",
    ]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix: Profit Drivers")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "03_correlation_heatmap.png"), dpi=140)
    plt.close(fig)

    # 4. Commission rate vs Uber Eats net profit (scatter w/ trend)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.regplot(data=df, x="CommissionRate", y="UberEatsNetProfit", scatter_kws={"alpha": 0.3}, ax=ax, color="#d6604d")
    ax.set_title("Commission Rate vs. Uber Eats Net Profit")
    ax.set_xlabel("Commission Rate")
    ax.set_ylabel("Uber Eats Net Profit ($)")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "04_commission_vs_profit.png"), dpi=140)
    plt.close(fig)

    # 5. Model performance: predicted vs actual (best model)
    best_model = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    preds = best_model.predict(X_test)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(y_test, preds, alpha=0.4, color="#4575b4")
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, "k--", lw=1.5)
    ax.set_xlabel("Actual Total Net Profit ($)")
    ax.set_ylabel("Predicted Total Net Profit ($)")
    ax.set_title("Predicted vs. Actual Net Profit (Best Model)")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "05_predicted_vs_actual.png"), dpi=140)
    plt.close(fig)

    # 6. Feature importance (if tree-based)
    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(8, 6))
        importances[::-1].plot(kind="barh", ax=ax, color="#41ab5d")
        ax.set_title("Top 15 Feature Importances (Best Model)")
        ax.set_xlabel("Importance")
        plt.tight_layout()
        fig.savefig(os.path.join(PLOTS_DIR, "06_feature_importance.png"), dpi=140)
        plt.close(fig)

    print(f"Saved plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
