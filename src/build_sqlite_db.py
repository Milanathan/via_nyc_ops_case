"""Build a tiny, reproducible SQLite database from NYC TLC FOIL Uber data.

Why this exists
---------------
Via's Strategy and Operations roles lean on SQL for fast, repeatable KPI work.
This script turns a raw CSV into:
- a cleaned dataset
- a lightweight SQLite database
- a handful of KPI extracts computed purely in SQL

Data source
-----------
The input file is the public Uber Jan-Feb 2015 base-level daily dataset that
FiveThirtyEight published as part of a TLC FOIL response.

Usage
-----
python -m src.build_sqlite_db

Outputs
-------
- data/processed/uber_daily_base_clean.csv
- data/processed/uber_foil.sqlite
- reports/tables/*.csv
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Parse dates and add a few useful features.
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df["day_of_week"] = df["date"].dt.dayofweek  # Monday=0
    df["day_name"] = df["date"].dt.day_name()
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["month"] = df["date"].dt.month

    # Store ISO date strings in SQLite for portability.
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    # Basic hygiene.
    df = df.rename(columns={"dispatching_base_number": "base"})
    df = df[["base", "date", "month", "day_of_week", "day_name", "is_weekend", "active_vehicles", "trips"]]
    df = df.sort_values(["date", "base"]).reset_index(drop=True)

    return df


def _write_sqlite(df: pd.DataFrame, db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        df.to_sql("uber_daily_base", conn, if_exists="replace", index=False)

        conn.execute("CREATE INDEX idx_uber_daily_base_date ON uber_daily_base(date)")
        conn.execute("CREATE INDEX idx_uber_daily_base_base ON uber_daily_base(base)")
        conn.commit()
    finally:
        conn.close()


def _export_sql_tables(db_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        queries: dict[str, str] = {
            "kpi_total_by_day": """
                SELECT
                    date,
                    SUM(trips) AS total_trips,
                    SUM(active_vehicles) AS total_active_vehicles,
                    1.0 * SUM(trips) / NULLIF(SUM(active_vehicles), 0) AS trips_per_active_vehicle
                FROM uber_daily_base
                GROUP BY date
                ORDER BY date;
            """,
            "kpi_base_totals": """
                SELECT
                    base,
                    SUM(trips) AS trips,
                    SUM(active_vehicles) AS active_vehicles,
                    1.0 * SUM(trips) / NULLIF(SUM(active_vehicles), 0) AS trips_per_vehicle,
                    1.0 * SUM(trips) / (SELECT SUM(trips) FROM uber_daily_base) AS trip_share
                FROM uber_daily_base
                GROUP BY base
                ORDER BY trips DESC;
            """,
            "kpi_total_by_dow": """
                WITH daily AS (
                    SELECT
                        date,
                        day_of_week,
                        day_name,
                        SUM(trips) AS total_trips,
                        SUM(active_vehicles) AS total_active_vehicles
                    FROM uber_daily_base
                    GROUP BY date, day_of_week, day_name
                )
                SELECT
                    day_of_week,
                    day_name,
                    AVG(total_trips) AS avg_total_trips,
                    AVG(total_active_vehicles) AS avg_total_active_vehicles,
                    AVG(1.0 * total_trips / NULLIF(total_active_vehicles, 0)) AS avg_trips_per_active_vehicle
                FROM daily
                GROUP BY day_of_week, day_name
                ORDER BY day_of_week;
            """,
            "kpi_base_utilisation_stats": """
                SELECT
                    base,
                    AVG(1.0 * trips / NULLIF(active_vehicles, 0)) AS avg_trips_per_vehicle,
                    MIN(1.0 * trips / NULLIF(active_vehicles, 0)) AS min_trips_per_vehicle,
                    MAX(1.0 * trips / NULLIF(active_vehicles, 0)) AS max_trips_per_vehicle
                FROM uber_daily_base
                GROUP BY base
                ORDER BY avg_trips_per_vehicle DESC;
            """,
        }

        for name, sql in queries.items():
            out = pd.read_sql_query(sql, conn)
            out.to_csv(out_dir / f"{name}.csv", index=False)

    finally:
        conn.close()


def main() -> None:
    root = _project_root()

    raw_path = root / "data" / "raw" / "uber_jan_feb_2015.csv"
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    tables_dir = root / "reports" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = _read_raw(raw_path)

    clean_csv = processed_dir / "uber_daily_base_clean.csv"
    df.to_csv(clean_csv, index=False)

    db_path = processed_dir / "uber_foil.sqlite"
    _write_sqlite(df, db_path)

    _export_sql_tables(db_path, tables_dir)

    print(f"Wrote cleaned CSV: {clean_csv}")
    print(f"Wrote SQLite DB:   {db_path}")
    print(f"Wrote KPI tables:  {tables_dir}")


if __name__ == "__main__":
    main()
