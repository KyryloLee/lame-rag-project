"""Path resolution for the local Parquet lake, seed CSVs, and catalog DB."""

from __future__ import annotations

import json
from pathlib import Path

from rag.config import ROOT, Settings

SQL_DIR = ROOT / "dwh_sql"
SEED_DIR = ROOT / "data" / "seed"
MARTS_TABLES = ("dim_products", "dim_customers", "fact_orders", "fact_warranty_claims")
RAW_TABLES = ("products", "customers", "orders", "warranty_claims")


def sql_file(name: str) -> Path:
    return SQL_DIR / name


def read_manifest(settings: Settings) -> dict:
    path = settings.path(settings.dwh_root) / "manifest.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def marts_glob(lake: Path, table: str) -> str:
    return str((lake / "marts" / table / "**" / "*.parquet").resolve())


def raw_glob(lake: Path, table: str) -> str:
    return str((lake / "raw" / f"{table}.parquet").resolve())
