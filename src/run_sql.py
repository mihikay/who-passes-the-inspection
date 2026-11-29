"""Build the DuckDB database and run the SQL analysis queries.

Usage: python -m src.run_sql
Creates data/processed/inspections.duckdb and one CSV per query in dashboard/.
"""
from __future__ import annotations

import re
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "processed" / "inspections.duckdb"
OUT = ROOT / "dashboard"


def split_named(sql: str) -> list[tuple[str, str]]:
    parts = re.split(r"^-- name:\s*(\w+)\s*$", sql, flags=re.M)
    return [(parts[i], parts[i + 1].strip().rstrip(";")) for i in range(1, len(parts), 2)]


def main() -> None:
    DB.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    con = duckdb.connect(str(DB))
    con.execute(f"SET file_search_path='{ROOT}'")
    con.execute((ROOT / "sql" / "01_schema.sql").read_text())
    for name, q in split_named((ROOT / "sql" / "02_analysis.sql").read_text()):
        df = con.execute(q).df()
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:26s} {len(df):5d} rows -> dashboard/{name}.csv")
    con.close()


if __name__ == "__main__":
    main()
