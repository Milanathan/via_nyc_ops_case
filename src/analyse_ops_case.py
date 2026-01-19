"""Analyse TLC FOIL Uber data as an operations case study.

What this produces
------------------
- A set of figures in reports/figures/
- A short executive memo in reports/executive_memo.md
- A few modelling outputs in reports/tables/

This is intentionally written like a small consulting engagement:
clean data -> compute KPIs -> model relationships -> translate into action.

Run:
    python -m src.analyse_ops_case

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def processed_csv(self) -> Path:
        return self.root / "data" / "processed" / "uber_daily_base_clean.csv"

    @property
    def figures_dir(self) -> Path:
        return self.root / "reports" / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.root / "reports" / "tables"

    @property
    def memo_path(self) -> Path:
        return self.root / "reports" / "executive_memo.md"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    return df


def _daily_totals(df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        df.groupby("date", as_index=False)
        .agg(total_trips=("trips", "sum"), total_active_vehicles=("active_vehicles", "sum"))
        .sort_values("date")
    )
    daily["trips_per_active_vehicle"] = daily["total_trips"] / daily["total_active_vehicles"].replace({0: np.nan})
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["day_name"] = daily["date"].dt.day_name()
    return daily


def _base_totals(df: pd.DataFrame) -> pd.DataFrame:
    base = (
        df.groupby("base", as_index=False)
        .agg(trips=("trips", "sum"), active_vehicles=("active_vehicles", "sum"))
        .sort_values("trips", ascending=False)
    )
    base["trips_per_vehicle"] = base["trips"] / base["active_vehicles"].replace({0: np.nan})
    base["trip_share"] = base["trips"] / base["trips"].sum()
    return base


def _plot_time_series(daily: pd.DataFrame, y: str, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily["date"], daily[y])
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(y.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_base_share(base: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(base["base"], base["trip_share"] * 100)
    ax.set_title("Trip share by dispatching base (Jan-Feb 2015)")
    ax.set_xlabel("Dispatching base")
    ax.set_ylabel("Share of trips (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_utilisation_by_base(df: pd.DataFrame, out_path: Path) -> None:
    tmp = df.copy()
    tmp["trips_per_vehicle"] = tmp["trips"] / tmp["active_vehicles"].replace({0: np.nan})

    bases = sorted(tmp["base"].unique())
    data = [tmp.loc[tmp["base"] == b, "trips_per_vehicle"].dropna().values for b in bases]

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.boxplot(data, labels=bases, showfliers=False)
    ax.set_title("Daily trips per active vehicle, by base")
    ax.set_xlabel("Dispatching base")
    ax.set_ylabel("Trips per active vehicle")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_dow_pattern(daily: pd.DataFrame, out_path: Path) -> None:
    dow = (
        daily.groupby(["day_of_week", "day_name"], as_index=False)
        .agg(avg_total_trips=("total_trips", "mean"), avg_total_active_vehicles=("total_active_vehicles", "mean"))
        .sort_values("day_of_week")
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(dow["day_name"], dow["avg_total_trips"])
    ax.set_title("Average total trips by day of week")
    ax.set_xlabel("Day of week")
    ax.set_ylabel("Average total trips")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _run_regression(df: pd.DataFrame) -> pd.DataFrame:
    """Log-log model with base + day-of-week fixed effects.

    This is not a causal estimate. It is a compact way to describe how trips and
    supply move together in this snapshot.
    """

    tmp = df.copy()
    tmp = tmp[tmp["active_vehicles"] > 0].copy()
    tmp["log_trips"] = np.log(tmp["trips"])
    tmp["log_active_vehicles"] = np.log(tmp["active_vehicles"])
    tmp["t"] = (tmp["date"] - tmp["date"].min()).dt.days

    model = smf.ols(
        "log_trips ~ log_active_vehicles + C(base) + C(day_of_week) + t",
        data=tmp,
    ).fit()

    # Clean coefficient table for GitHub.
    params = model.params.rename("coef")
    conf = model.conf_int()
    conf.columns = ["ci_low", "ci_high"]
    out = pd.concat([params, conf, model.pvalues.rename("p_value")], axis=1).reset_index().rename(columns={"index": "term"})

    # Attach headline stats.
    out.attrs["r_squared"] = float(model.rsquared)
    out.attrs["n_obs"] = int(model.nobs)

    return out


def _forecast_total_trips(daily: pd.DataFrame) -> pd.DataFrame:
    """A small, transparent forecast backtest.

    Model: total_trips_t ~ day_of_week dummies + lag1 total_trips

    Train: all but last 14 days.
    Test:  last 14 days.
    """

    df = daily.copy().sort_values("date")
    df["lag1_trips"] = df["total_trips"].shift(1)

    # One-hot day of week.
    dummies = pd.get_dummies(df["day_of_week"], prefix="dow", drop_first=False)
    X = pd.concat([dummies, df[["lag1_trips"]]], axis=1)
    y = df["total_trips"]

    # Drop the first row (no lag).
    mask = X["lag1_trips"].notna()
    X = X.loc[mask]
    y = y.loc[mask]
    dates = df.loc[mask, "date"]

    # Split.
    test_horizon = 14
    split_idx = len(X) - test_horizon
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    dates_test = dates.iloc[split_idx:]

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    out = pd.DataFrame({
        "date": dates_test,
        "actual_total_trips": y_test.values,
        "pred_total_trips": y_pred,
    })
    out["abs_error"] = (out["actual_total_trips"] - out["pred_total_trips"]).abs()

    out.attrs["mae"] = float(mean_absolute_error(out["actual_total_trips"], out["pred_total_trips"]))

    # MAPE with a guard.
    out.attrs["mape"] = float((out["abs_error"] / out["actual_total_trips"].replace({0: np.nan})).mean())

    return out


def _scenario_capacity(daily: pd.DataFrame) -> pd.DataFrame:
    """A simple capacity planning scenario.

    Question:
    If daily demand rises by 15% vs the recent average, how many active vehicles
    would we need to keep utilisation no worse than today's 75th percentile?

    This is a deliberately simple model. The value is in clarity.
    """

    df = daily.copy().sort_values("date")

    # Use the last 4 weeks as 'recent'.
    recent = df.tail(28)
    baseline_trips = float(recent["total_trips"].mean())
    baseline_vehicles = float(recent["total_active_vehicles"].mean())

    target_trips = baseline_trips * 1.15

    utilisation_p75 = float(recent["trips_per_active_vehicle"].quantile(0.75))

    vehicles_needed = target_trips / utilisation_p75
    addl_vehicles = vehicles_needed - baseline_vehicles

    out = pd.DataFrame(
        {
            "metric": [
                "Baseline (recent avg) total trips",
                "Baseline (recent avg) active vehicles",
                "Target total trips (+15%)",
                "Utilisation target (recent 75th pct trips per vehicle)",
                "Active vehicles required to hit utilisation target",
                "Additional active vehicles vs baseline",
            ],
            "value": [
                baseline_trips,
                baseline_vehicles,
                target_trips,
                utilisation_p75,
                vehicles_needed,
                addl_vehicles,
            ],
        }
    )

    return out


def _write_memo(
    *,
    memo_path: Path,
    daily: pd.DataFrame,
    base: pd.DataFrame,
    reg_table: pd.DataFrame,
    forecast_table: pd.DataFrame,
    scenario_table: pd.DataFrame,
) -> None:
    """Write a concise, decision-oriented memo.

    This is meant to read like a Strategy and Operations note:
    - what we looked at
    - what we learned
    - what it implies for decisions

    The numbers are computed from outputs already produced in this repo.
    """

    # Peak day.
    peak_row = daily.loc[daily["total_trips"].idxmax()]
    peak_date = peak_row["date"].strftime("%Y-%m-%d")
    peak_trips = int(peak_row["total_trips"])
    peak_vehicles = int(peak_row["total_active_vehicles"])
    peak_util = float(peak_row["trips_per_active_vehicle"])

    # System-wide utilisation distribution.
    avg_util = float(daily["trips_per_active_vehicle"].mean())
    util_p10 = float(daily["trips_per_active_vehicle"].quantile(0.10))
    util_p90 = float(daily["trips_per_active_vehicle"].quantile(0.90))

    # Day-of-week pattern.
    dow = (
        daily.groupby(["day_of_week", "day_name"], as_index=False)
        .agg(avg_total_trips=("total_trips", "mean"), avg_util=("trips_per_active_vehicle", "mean"))
        .sort_values("day_of_week")
    )
    dow_high = dow.loc[dow["avg_total_trips"].idxmax()]
    dow_low = dow.loc[dow["avg_total_trips"].idxmin()]

    # Concentration.
    top_base = base.iloc[0]
    top_base_code = str(top_base["base"])
    top_base_share = float(top_base["trip_share"]) * 100
    top4_share = float(base.head(4)["trip_share"].sum()) * 100

    # Base utilisation spread.
    base_util_min = float(base["trips_per_vehicle"].min())
    base_util_max = float(base["trips_per_vehicle"].max())
    base_util_min_base = str(base.loc[base["trips_per_vehicle"].idxmin(), "base"])
    base_util_max_base = str(base.loc[base["trips_per_vehicle"].idxmax(), "base"])

    # Regression: elasticity term.
    elasticity_row = reg_table.loc[reg_table["term"] == "log_active_vehicles"].iloc[0]
    elasticity = float(elasticity_row["coef"])
    elasticity_ci = (float(elasticity_row["ci_low"]), float(elasticity_row["ci_high"]))
    r2 = float(reg_table.attrs.get("r_squared", float("nan")))

    # Forecast backtest.
    mae = float(forecast_table.attrs.get("mae", float("nan")))
    mape = float(forecast_table.attrs.get("mape", float("nan")))

    # Capacity scenario.
    scenario_vals = dict(zip(scenario_table["metric"], scenario_table["value"]))
    baseline_trips = float(scenario_vals["Baseline (recent avg) total trips"])
    baseline_vehicles = float(scenario_vals["Baseline (recent avg) active vehicles"])
    target_trips = float(scenario_vals["Target total trips (+15%)"])
    util_target = float(scenario_vals["Utilisation target (recent 75th pct trips per vehicle)"])
    vehicles_needed = float(scenario_vals["Active vehicles required to hit utilisation target"])
    addl_vehicles = float(scenario_vals["Additional active vehicles vs baseline"])

    memo = f"""# NYC on-demand mobility ops snapshot (Uber TLC FOIL data, Jan–Feb 2015)

## Objective
Use daily base-level activity to (1) describe demand and supply patterns and (2) translate demand growth into an **active fleet** requirement.

## Data
Daily totals by Uber dispatching base in NYC from **2015-01-01 to 2015-02-28**:
- **Trips** (demand proxy)
- **Active vehicles** (supply proxy)

> Note: this dataset is daily and base-level only. It cannot directly measure service quality (ETAs, cancel rates), trip geography, or trip duration.

## Key takeaways
- **Peak demand day:** **{peak_date}** with **{peak_trips:,} trips** (and **{peak_vehicles:,} active vehicles**, **{peak_util:.2f} trips/vehicle**).
- **Utilisation (system-wide):** mean **{avg_util:.2f} trips/active vehicle**, typically ranging from **{util_p10:.2f}** (10th pct) to **{util_p90:.2f}** (90th pct).
- **Day-of-week pattern:** {dow_high['day_name']} shows the highest average demand (**{dow_high['avg_total_trips']:,.0f} trips/day**) and the highest utilisation (**{dow_high['avg_util']:.2f} trips/vehicle**). {dow_low['day_name']} is lowest (**{dow_low['avg_total_trips']:,.0f} trips/day**).
- **Concentration by base:** **{top_base_code}** accounts for **{top_base_share:.1f}%** of all trips. The top 4 bases account for **{top4_share:.1f}%**.
- **Base utilisation spread:** average trips/vehicle ranges from **{base_util_min:.2f}** ({base_util_min_base}) to **{base_util_max:.2f}** ({base_util_max_base}).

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
- **Elasticity of trips w.r.t. active vehicles:** **{elasticity:.3f}**
- 95% CI: **[{elasticity_ci[0]:.3f}, {elasticity_ci[1]:.3f}]**
- **R²:** {r2:.3f}

Interpretation: in this snapshot, days with more active vehicles also have more trips. This is **not causal**, but it supports quick capacity conversations.

Coefficient table: `reports/tables/regression_coefficients.csv`

### 2) Transparent forecast backtest
A simple model (**day-of-week + yesterday’s trips**) was backtested on the final 14 days:
- **MAE:** {mae:,.0f} trips
- **MAPE:** {mape:.2%}

Backtest results: `reports/tables/forecast_backtest.csv`

## Capacity planning scenario
Question: if demand rises **+15%** versus the most recent 4-week average (Feb 2015), how many additional active vehicles are needed to keep utilisation **no worse than the recent 75th percentile**?

- Baseline (recent avg) trips/day: **{baseline_trips:,.0f}**
- Baseline (recent avg) active vehicles/day: **{baseline_vehicles:,.0f}**
- Target trips/day (+15%): **{target_trips:,.0f}**
- Utilisation target (recent 75th pct): **{util_target:.2f} trips/vehicle**
- Active vehicles required: **{vehicles_needed:,.0f}**
- **Additional active vehicles vs baseline:** **{addl_vehicles:,.0f}** (≈ **{(addl_vehicles / baseline_vehicles):.1%}**)

Scenario table: `reports/tables/capacity_scenario.csv`

## How this maps to Strategy and Ops work
- **Partner conversations:** clear “demand to supply to capacity” narrative backed by auditable outputs.
- **Operating plan:** translate growth targets into fleet requirements, with explicit assumptions.
- **Where to go next:** pair this with service KPIs (ETAs/cancels), time-of-day patterns, and spatial demand to make the fleet plan operationally actionable.

---
Author: Milana Nathan
"""

    memo_path.write_text(memo, encoding="utf-8")



def main() -> None:
    paths = Paths(root=_project_root())

    paths.figures_dir.mkdir(parents=True, exist_ok=True)
    paths.tables_dir.mkdir(parents=True, exist_ok=True)

    df = _load_clean(paths.processed_csv)

    daily = _daily_totals(df)
    base = _base_totals(df)

    # Figures
    _plot_time_series(daily, "total_trips", "Total daily trips (all bases)", paths.figures_dir / "01_total_trips.png")
    _plot_time_series(
        daily,
        "total_active_vehicles",
        "Total daily active vehicles (all bases)",
        paths.figures_dir / "02_total_active_vehicles.png",
    )
    _plot_time_series(
        daily,
        "trips_per_active_vehicle",
        "Trips per active vehicle (all bases)",
        paths.figures_dir / "03_total_utilisation.png",
    )
    _plot_base_share(base, paths.figures_dir / "04_base_trip_share.png")
    _plot_utilisation_by_base(df, paths.figures_dir / "05_utilisation_by_base.png")
    _plot_dow_pattern(daily, paths.figures_dir / "06_dow_pattern_total_trips.png")

    # Regression
    reg_table = _run_regression(df)
    reg_out = paths.tables_dir / "regression_coefficients.csv"
    reg_table.to_csv(reg_out, index=False)

    # Forecast backtest
    forecast_table = _forecast_total_trips(daily)
    forecast_out = paths.tables_dir / "forecast_backtest.csv"
    forecast_table.to_csv(forecast_out, index=False)

    # Scenario
    scenario_table = _scenario_capacity(daily)
    scenario_out = paths.tables_dir / "capacity_scenario.csv"
    scenario_table.to_csv(scenario_out, index=False)

    # Memo
    _write_memo(
        memo_path=paths.memo_path,
        daily=daily,
        base=base,
        reg_table=reg_table,
        forecast_table=forecast_table,
        scenario_table=scenario_table,
    )

    print("Wrote figures to:", paths.figures_dir)
    print("Wrote tables to:", paths.tables_dir)
    print("Wrote memo to:", paths.memo_path)


if __name__ == "__main__":
    main()
