# SkyCity Auckland — Predictive Modeling & Profit Optimization

A working Python project that turns historical multi-channel restaurant data
into predictive and prescriptive intelligence: profit prediction models,
a what-if scenario simulator, a profit-maximizing optimizer, and an
interactive Streamlit dashboard.

## What's inside

```
skycity_project/
├── data/
│   └── restaurants.csv              # source dataset (1,696 restaurant-months)
├── src/
│   ├── feature_engineering.py       # shared feature logic (used everywhere)
│   ├── train_models.py              # trains & evaluates Linear/RF/GBR(+XGBoost)
│   ├── generate_plots.py            # EDA + model diagnostic charts
│   ├── scenario_simulation.py       # "what-if" engine (ML + analytical layers)
│   └── optimize.py                  # prescriptive optimization + KPIs
├── app/
│   └── streamlit_app.py             # interactive dashboard
├── models/                          # saved trained model + metadata (generated)
├── outputs/                         # metrics.json + plots/ (generated)
├── main.py                          # runs the whole pipeline end to end
└── requirements.txt
```

## Setup

```bash
cd skycity_project
python3 -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

> XGBoost is optional — the pipeline trains and runs fine without it
> (Gradient Boosting wins on this dataset anyway).

## Run the pipeline

```bash
python main.py
```

This will:
1. Train Linear Regression, Random Forest, and Gradient Boosting models to
   predict **Total Monthly Net Profit**, pick the best one by RMSE, and save
   it to `models/best_model.joblib`.
2. Generate 6 EDA / diagnostic charts into `outputs/plots/`.
3. Run a sample scenario-simulation and optimization demo in the console.

**Results on this dataset** (held-out test set):

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Gradient Boosting** | **~820** | **~640** | **~0.98** |
| Random Forest | ~1,170 | ~860 | ~0.96 |
| Linear Regression | ~1,900 | ~1,310 | ~0.89 |

## Launch the dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard lets you:
- Pick any of the 1,696 restaurant-months as a baseline
- Drag sliders for In-Store share, Uber Eats / DoorDash / Self-Delivery
  shares, commission rate, self-delivery cost, delivery radius, and growth
  factor
- See live ML-predicted and formula-based ("analytical") profit estimates
  side by side, plus a channel-level profit breakdown chart
- Explore commission-rate sensitivity and a self-delivery-share sweep
- Click "Run optimization" to get the profit-maximizing channel mix and
  KPIs (Profit Sensitivity Index, Channel Mix Efficiency Score,
  Optimization Uplift %) for the selected restaurant

## How the "what-if" engine works

Two complementary layers, both built from the same underlying data:

1. **ML layer** — the trained Gradient Boosting model. Captures non-linear,
   learned relationships (e.g. diminishing returns, interaction effects)
   but is most reliable within the range of historical data.
2. **Analytical layer** — a transparent recompute: `Revenue × Share − COGS
   − OPEX − Commission (aggregator channels) − Delivery Cost (self-delivery)`.
   Fully interpretable and safe to extrapolate outside the historical range
   (e.g. testing a 0% self-delivery share or a 45% commission rate).

A key data nuance handled correctly throughout: `InStoreShare` is the
share of **all** orders that are walk-in (0–1, independent), while
`UE_share` + `DD_share` + `SD_share` always sum to 1 — they describe how
**delivery** orders split across the three delivery channels. All
simulation and optimization code re-normalizes shares respecting this
structure.

## Why a derivative-free optimizer

`src/optimize.py` uses `scipy.optimize.differential_evolution` rather than
a gradient method (e.g. SLSQP). The winning model is a tree ensemble
(Gradient Boosting / Random Forest), whose prediction surface is a step
function — gradients are zero almost everywhere, so gradient-based solvers
get stuck immediately at the starting point. Differential evolution is
derivative-free and finds real improvements (≈10–20% profit uplift on
sampled restaurants in testing).

## Extending the project

- Add more decision variables to `DECISION_VARS` in `feature_engineering.py`
  and they'll automatically flow into sensitivity analysis.
- Swap in real restaurant data by matching the column names in
  `data/restaurants.csv`.
- Install `xgboost` to let it compete in the model bake-off automatically —
  no code changes needed.
