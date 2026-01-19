# NYC on-demand mobility ops case study (TLC FOIL data)

This repository is a compact, end-to-end operations case study using **NYC public mobility data**.

It is designed to mirror the day-to-day shape of a Strategy and Operations engagement at Via: pull the signal out of the noise, translate it into decisions, and leave behind something reproducible.

## The question

If you are scaling an on-demand service in a dense city, two questions show up fast:

1) What do demand and supply look like day-to-day?
2) If demand grows, what does that imply for the active fleet you need to keep performance stable?

## Data

- **Uber Jan-Feb 2015 base-level daily data** (active vehicles and trips), published by FiveThirtyEight as part of a TLC FOIL response.
- **TLC taxi zone lookup table** (borough and zone names).

The raw files are small and included in `data/raw/` for convenience.

## What this repo delivers

- A **cleaned dataset** (`data/processed/uber_daily_base_clean.csv`)
- A lightweight **SQLite database** (`data/processed/uber_foil.sqlite`)
- KPI extracts computed in **pure SQL** (`reports/tables/kpi_*.csv`)
- A short **executive memo** (`reports/executive_memo.md`)
- Figures ready to drop into slides (`reports/figures/*.png`)

## Results at a glance

Open `reports/executive_memo.md` for the headline story.

A few of the supporting visuals are embedded below.

### Total trips over time

![Total trips](reports/figures/01_total_trips.png)

### Utilisation (trips per active vehicle)

![Utilisation](reports/figures/03_total_utilisation.png)

### Trip share by dispatching base

![Trip share](reports/figures/04_base_trip_share.png)

## How to run

```bash
# From the repo root
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Build the SQLite DB + SQL KPI extracts
python -m src.build_sqlite_db

# 2) Run the analysis, generate figures, export modelling outputs, write the memo
python -m src.analyse_ops_case
```

## Notes

- The regression in the memo is **descriptive**, not causal.
- The goal is clarity and decision support: something you could explain to a partner in five minutes, and defend under questioning.

## Author

Milana Nathan
