# NYC on-demand mobility ops snapshot (Uber TLC FOIL data, Jan–Feb 2015)

## Objective
Use daily base-level activity to (1) describe demand and supply patterns and (2) translate demand growth into an **active fleet** requirement.

## Data
Daily totals by Uber dispatching base in NYC from **2015-01-01 to 2015-02-28**:
- **Trips** (demand proxy)
- **Active vehicles** (supply proxy)

> Note: this dataset is daily and base-level only. It cannot directly measure service quality (ETAs, cancel rates), trip geography, or trip duration.

## Key takeaways
- **Peak demand day:** **2015-02-20** with **100,915 trips** (and **9,649 active vehicles**, **10.46 trips/vehicle**).
- **Utilisation (system-wide):** mean **8.85 trips/active vehicle**, typically ranging from **7.26** (10th pct) to **10.56** (90th pct).
- **Day-of-week pattern:** Saturday shows the highest average demand (**83,481 trips/day**) and the highest utilisation (**10.42 trips/vehicle**). Monday is lowest (**57,975 trips/day**).
- **Concentration by base:** **B02764** accounts for **46.4%** of all trips. The top 4 bases account for **93.0%**.
- **Base utilisation spread:** average trips/vehicle ranges from **7.15** (B02512) to **9.27** (B02682).

## Figures
1) Total trips over time: `reports/figures/01_total_trips.png`  
2) Active vehicles over time: `reports/figures/02_total_active_vehicles.png`  
3) Trips per active vehicle (utilisation): `reports/figures/03_total_utilisation.png`  
4) Trip share by base: `reports/figures/04_base_trip_share.png`  
5) Daily utilisation spread by base: `reports/figures/05_utilisation_by_base.png`  
6) Day-of-week demand pattern: `reports/figures/06_dow_pattern_total_trips.png`

## Modelling layer (decision support, not causal)
### 1) Supply–demand co-movement (descriptive)
A log–log regression with base and day-of-week fixed effects suggests:
- **Elasticity of trips w.r.t. active vehicles:** **1.241**
- 95% CI: **[1.185, 1.297]**
- **R²:** 0.992

Interpretation: in this snapshot, days with more active vehicles also have more trips. This is **not causal**, but it supports quick capacity conversations.

Coefficient table: `reports/tables/regression_coefficients.csv`

### 2) Transparent forecast backtest
A simple model (**day-of-week + yesterday’s trips**) was backtested on the final 14 days:
- **MAE:** 7,114 trips
- **MAPE:** 8.84%

Backtest results: `reports/tables/forecast_backtest.csv`

## Capacity planning scenario
Question: if demand rises **+15%** versus the most recent 4-week average (Feb 2015), how many additional active vehicles are needed to keep utilisation **no worse than the recent 75th percentile**?

- Baseline (recent avg) trips/day: **79,342**
- Baseline (recent avg) active vehicles/day: **8,446**
- Target trips/day (+15%): **91,244**
- Utilisation target (recent 75th pct): **9.94 trips/vehicle**
- Active vehicles required: **9,179**
- **Additional active vehicles vs baseline:** **733** (≈ **8.7%**)

Scenario table: `reports/tables/capacity_scenario.csv`

## How this maps to Strategy and Ops work
- **Partner conversations:** clear “demand to supply to capacity” narrative backed by auditable outputs.
- **Operating plan:** translate growth targets into fleet requirements, with explicit assumptions.
- **Where to go next:** pair this with service KPIs (ETAs/cancels), time-of-day patterns, and spatial demand to make the fleet plan operationally actionable.

---
Author: Milana Nathan
