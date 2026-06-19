# Research Paper
## Predictive Modeling and Profit Optimization for Multi-Channel Restaurant Operations
### SkyCity Auckland Restaurants & Bars

---

### 1. Introduction

Delivery aggregators (Uber Eats, DoorDash) give restaurants reach and
volume but charge commissions of 20–40% per order, compressing margins.
Self-delivery avoids commissions but requires fixed per-order logistics
investment. In-store dining carries neither cost but is capacity-limited.
The strategic question every multi-channel restaurant faces is: **what mix
of channels, at what cost structure, maximizes net profit?**

This paper documents the exploratory analysis, modeling approach, and
findings from a dataset of 1,696 restaurant-months across SkyCity
Auckland's restaurant and bar portfolio (8 cuisine types, 4 business
segments, 4 subregions).

### 2. Data and Feature Engineering

The dataset includes per-restaurant monthly figures: order counts and
revenue by channel (in-store, Uber Eats, DoorDash, self-delivery), cost
rates (COGS, OPEX, aggregator commission, self-delivery cost per order),
delivery radius, a month-over-month growth factor, and order-share
variables.

**A key structural nuance**, confirmed during EDA: `InStoreShare` is the
share of *all* orders that are walk-in (ranges 0.03–0.55 and varies
per restaurant), while `UE_share`, `DD_share`, and `SD_share` describe how
*delivery* orders split across the three delivery channels — these three
always sum to exactly 1.0. Any feature engineering or simulation that
treats all four shares as one simplex (summing to 1) silently produces
wrong answers; this project's pipeline normalizes them as two separate
groups throughout.

Engineered features included: total revenue/profit, channel revenue
ratios, cost-to-revenue ratios, profit per order, channel-level margins,
two explicitly-requested interaction terms (`CommissionRate × UE_share`,
`DeliveryCostPerOrder × SD_share`), and growth-adjusted order volume.
Categorical fields (`CuisineType`, `Segment`, `Subregion`) were one-hot
encoded. No missing values were present in the source data; the top/bottom
1% of net-profit-per-order observations were flagged (not removed) as
extreme-margin cases for downstream review.

### 3. Exploratory Findings

![Profit by cuisine](plots/01_profit_by_cuisine.png)

Median total net profit varies meaningfully by cuisine type, with the
highest-volume categories showing both higher medians and wider spread —
consistent with scale amplifying both good and bad channel-mix decisions.

![Revenue mix by segment](plots/02_revenue_mix_by_segment.png)

Channel revenue composition differs by business segment (e.g. QSR vs.
Cafe), suggesting that a single company-wide channel-mix policy is
unlikely to be optimal across the whole portfolio.

![Correlation heatmap](plots/03_correlation_heatmap.png)

`InStoreShare` and `UE_share` show the strongest correlations with total
net profit among the decision variables — consistent with the sensitivity
results below. Cost rates (COGS, OPEX) correlate negatively with profit
per order, as expected.

![Commission vs profit](plots/04_commission_vs_profit.png)

Uber Eats net profit declines steadily as commission rate rises, turning
negative beyond a restaurant-specific break-even point (see Section 6).

### 4. Modeling Approach

Three models were trained to predict **Total Monthly Net Profit**:
Linear Regression (interpretability baseline), Random Forest, and
Gradient Boosting (XGBoost included automatically if installed, as an
optional extension). An 80/20 train/test split was used.

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Gradient Boosting** | **818.93** | **637.95** | **0.9791** |
| Random Forest | 1,171.83 | 858.77 | 0.9573 |
| Linear Regression | 1,896.27 | 1,313.93 | 0.8882 |

Gradient Boosting was selected as the production model. The gap between
Linear Regression and the tree-based models (R² 0.888 vs. 0.979) indicates
meaningful non-linearity and interaction effects in how channel mix and
cost variables jointly determine profit — exactly what the interaction
features and tree ensembles were designed to capture.

![Predicted vs actual](plots/05_predicted_vs_actual.png)

Predictions track the actual values closely across the full profit range,
including loss-making restaurant-months (bottom-left of the chart),
indicating the model generalizes well rather than only fitting the
profitable majority.

![Feature importance](plots/06_feature_importance.png)

/ *(if generated)* Order-share variables and cost rates dominate feature
importance, ahead of categorical (cuisine/segment/subregion) effects —
channel-mix decisions matter more to profit than restaurant category.

### 5. Sensitivity Analysis

A ±10% perturbation of each decision variable, holding others fixed,
produced the following average change in predicted profit:

| Variable | Avg. % profit change per +10% input |
|---|---|
| UE_share | +9.23% |
| InStoreShare | +5.86% |
| GrowthFactor | +1.12% |
| CommissionRate | +0.98% |
| DeliveryCostPerOrder | +0.34% |
| DeliveryRadiusKM | +0.27% |
| DD_share / SD_share | ~0.00%* |

*DD_share and SD_share show near-zero standalone sensitivity in this
perturbation test because, in the source data, these channels' shares
move together with UE_share inside the fixed delivery-channel simplex;
their effect shows up jointly with UE_share rather than independently.
The scenario simulator and optimizer (Section 6) correctly capture this
joint relationship when shares are changed together.

**Implication:** channel-mix decisions (which channel an order comes
from) have roughly an order of magnitude more profit impact than
cost-rate decisions (commission negotiation, delivery cost control) of
similar relative size. This does not mean cost negotiation is unimportant
— it means mix decisions should be evaluated first.

### 6. Scenario Simulation & Optimization

The scenario engine (`src/scenario_simulation.py`) supports two
complementary prediction layers — the trained ML model, and a transparent
analytical formula (`Revenue × Share − COGS − OPEX − Commission/DeliveryCost`)
for cross-checking and extrapolation beyond the training data's range.

**Break-even commission rate**: scanning commission rates against a
restaurant's Uber Eats channel profit identifies the rate at which that
channel turns loss-making — in the sampled restaurant, **43%**. This gives
a concrete, defensible number for commission negotiations.

**Self-delivery share sweep**: shifting order share from Uber Eats into
self-delivery increases total net profit monotonically across the tested
range in the sampled restaurant, reflecting the commission-vs-delivery-cost
trade-off built into the underlying economics.

**Prescriptive optimization** (`src/optimize.py`) uses derivative-free
global optimization (`scipy.optimize.differential_evolution`) — chosen
because the winning model is a tree ensemble whose prediction surface is
a step function, which causes gradient-based solvers to get stuck
immediately. Across sampled restaurants, the optimizer found channel-mix
and cost adjustments yielding **10–20% predicted profit uplift** versus
current strategy, generally by increasing in-store and self-delivery share
at the expense of aggregator reliance, within realistic operating bounds.

### 7. Recommendations

1. Prioritize channel-mix interventions over cost-rate negotiation when
   both are on the table — the sensitivity analysis shows mix has roughly
   5–9x the profit impact of a similarly-sized cost change.
2. Use each restaurant's break-even commission rate as a negotiation
   anchor with aggregator platforms.
3. Evaluate self-delivery expansion restaurant-by-restaurant: it is most
   attractive where delivery radius and order density keep the per-order
   delivery cost below the commission that would otherwise be paid.
4. Re-run the optimizer quarterly as cost rates and demand patterns shift,
   rather than treating any single channel-mix recommendation as
   permanent.

### 8. Limitations

The dataset is the project's illustrative SkyCity dataset; conclusions
should be validated by re-running this same pipeline against real
financial data before being used for binding strategic decisions. Model
accuracy is highest within the ranges observed in training data (e.g.
commission 20–40%, delivery radius 3–18km); the analytical layer should be
used, with appropriate caution, outside those ranges.
