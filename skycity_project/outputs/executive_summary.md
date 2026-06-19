# Executive Summary
## Predictive Modeling & Profit Optimization — SkyCity Auckland Restaurants & Bars

### Purpose
SkyCity restaurants currently rely on static financial reports that cannot
answer forward-looking questions — what happens if aggregator reliance
grows, if commissions rise, or if self-delivery expands. This project
builds a predictive model and a scenario-simulation/optimization engine so
channel decisions can be tested **before** they're made.

### What was built
- A profit-prediction model trained on 1,696 restaurant-months across 8
  cuisine types, 4 business segments, and 4 Auckland subregions.
- A "what-if" scenario simulator covering channel mix, commission rates,
  delivery cost, delivery radius, and growth assumptions.
- A prescriptive optimizer that recommends the profit-maximizing channel
  mix for any given restaurant.
- An interactive Streamlit dashboard for non-technical stakeholders.

### Headline results
- The best model (**Gradient Boosting**) explains **~98% of the variance**
  in monthly net profit (R² = 0.979) with a typical prediction error of
  roughly **$640** on profits that average in the thousands — accurate
  enough to support planning decisions.
- **Channel mix matters more than cost tweaks.** A 10% increase in Uber
  Eats order share moves predicted profit by ~9%; a 10% change in
  commission rate moves it by under 1%. Decisions about *where orders
  come from* carry more financial weight than fine-tuning *what platforms
  charge*.
- **In-store and self-delivery orders are markedly more profitable per
  order than aggregator orders**, because they avoid the ~20–35%
  commission aggregators charge. In the optimizer's sample runs, shifting
  mix toward in-store and self-delivery (while staying within realistic
  operational bounds) produced double-digit percentage profit uplifts
  versus current strategy.
- **There is a break-even commission rate** beyond which an aggregator
  channel stops being profitable for a given restaurant — typically in the
  35–45% range in this dataset — which gives a concrete number to anchor
  commission negotiations.

### Recommendations
1. **Treat aggregator commission caps as a negotiation floor, not a
   ceiling.** Use the restaurant-specific break-even commission rate as
   the walk-away point in vendor negotiations.
2. **Invest selectively in self-delivery capacity** where delivery radius
   and order density make the fixed cost per order ($0.89–$5.31 in this
   data) lower than the margin lost to aggregator commissions.
3. **Use the dashboard before, not after, channel-mix changes.** Run the
   what-if sliders on a candidate change (e.g. "grow DoorDash share by
   10%") to see the predicted profit impact before rolling it out.
4. **Re-train quarterly.** Commission structures and delivery economics
   shift; the model should be refreshed as new restaurant-month data
   becomes available.

### Caveats
- The model is trained on synthetic/illustrative restaurant data provided
  for this project; before using it for real budgeting decisions it should
  be re-trained on SkyCity's actual financial data using the same pipeline.
- Predictions are most reliable within the range of values seen in
  training data (e.g. commission rates 20–40%, delivery radius 3–18km).
  The analytical (formula-based) layer in the simulator should be used as
  a cross-check for scenarios outside that range.
