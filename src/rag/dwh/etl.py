"""Build Parquet datasets from seed CSVs and publish them atomically to DuckDB views."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from rag.config import ROOT, Settings
from rag.dwh.connection import connect_write
from rag.dwh.paths import MARTS_TABLES, RAW_TABLES, marts_glob, raw_glob, sql_file
from rag.dwh.seed import generate_seed_csvs, raw_load_sql, raw_schemas

PARTITION_COLUMNS = {
    "fact_orders": ["order_year", "order_month"],
    "fact_warranty_claims": ["claim_year", "claim_month"],
}
MARTS_COLUMNS = {
    "dim_products": [
        "product_id", "product_name", "category", "unit_price", "unit_cost",
        "launch_date", "warranty_policy_code", "recall_bulletin_code",
    ],
    "dim_customers": ["customer_id", "customer_name", "region", "segment", "signup_date"],
    "fact_orders": [
        "order_id", "customer_id", "product_id", "order_date", "quantity",
        "unit_price", "discount_amount", "net_revenue", "cost", "status",
        "channel", "batch_code", "warranty_registered_at", "order_year", "order_month",
    ],
    "fact_warranty_claims": [
        "claim_id", "order_id", "customer_id", "product_id", "claim_date",
        "failure_code", "batch_code", "repair_cost", "resolution_days", "status",
        "claim_year", "claim_month",
    ],
}


def run_sql_file(con: duckdb.DuckDBPyConnection, path: Path, seed_dir: Path | None = None) -> None:
    text = path.read_text(encoding="utf-8")
    if seed_dir is not None:
        text = text.replace("{{SEED_DIR}}", str(seed_dir.resolve()).replace("'", "''"))
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("--")]
    for stmt in "\n".join(lines).split(";"):
        if stmt.strip():
            con.execute(stmt)


def view_definitions(lake: Path) -> dict[str, str]:
    """Absolute-path read_parquet views over the published Parquet datasets."""
    defs: dict[str, str] = {}
    for table in MARTS_TABLES:
        cols = ", ".join(MARTS_COLUMNS[table])
        defs[f"marts.{table}"] = (
            f"CREATE OR REPLACE VIEW marts.{table} AS\n"
            f"SELECT {cols}\n"
            f"FROM read_parquet('{marts_glob(lake, table)}', "
            "hive_partitioning=true, union_by_name=true)"
        )
    schemas = raw_schemas()
    for table in RAW_TABLES:
        cols = ", ".join(schemas[f"raw_{table}"])
        defs[f"raw.{table}"] = (
            f"CREATE OR REPLACE VIEW raw.{table} AS\n"
            f"SELECT {cols}\n"
            f"FROM read_parquet('{raw_glob(lake, table)}', "
            "hive_partitioning=true, union_by_name=true)"
        )
    return defs


def refresh_views(catalog_db: Path, lake: Path, memory_limit: str = "1GB") -> None:
    con = connect_write(catalog_db, memory_limit)
    try:
        con.execute("CREATE SCHEMA IF NOT EXISTS marts")
        con.execute("CREATE SCHEMA IF NOT EXISTS raw")
        for ddl in view_definitions(lake).values():
            con.execute(ddl)
    finally:
        con.close()


def _file_stats(path: Path) -> dict[str, int]:
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = [p for p in path.rglob("*.parquet") if p.is_file()]
    else:
        files = []
    return {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def build_dwh(settings: Settings, reseed: bool = False, seed_dir: Path | None = None) -> dict:
    """Seed -> staging DuckDB -> Parquet -> atomic swap -> refresh views.

    Returns a build report with build_id, per-table row/file counts and timing.
    """
    import time

    t0 = time.perf_counter()
    lake = settings.path(settings.dwh_root)
    seed_dir = Path(seed_dir) if seed_dir else settings.path("data/seed")
    catalog_db = settings.path(settings.dwh_catalog_db)
    data_dir = lake.parent
    data_dir.mkdir(parents=True, exist_ok=True)

    csv_names = ("products.csv", "customers.csv", "orders.csv", "warranty_claims.csv")
    need_seed = reseed or not all((seed_dir / n).is_file() for n in csv_names)
    sources = generate_seed_csvs(seed_dir) if need_seed else {
        n: hashlib.sha256((seed_dir / n).read_bytes()).hexdigest() for n in csv_names
    }

    build_id = uuid.uuid4().hex[:10]
    staging_db = data_dir / f".staging_{build_id}.duckdb"
    new_lake = data_dir / f"lake.new_{build_id}"
    old_lake = data_dir / f"lake.old_{build_id}"
    swapped = False

    try:
        (new_lake / "raw").mkdir(parents=True, exist_ok=True)
        (new_lake / "marts").mkdir(parents=True, exist_ok=True)

        con = connect_write(staging_db, settings.duckdb_memory_limit)
        try:
            con.execute(raw_load_sql(seed_dir))
            run_sql_file(con, sql_file("01_marts_ddl.sql"))
            run_sql_file(con, sql_file("02_marts_build.sql"))

            # Copy raw tables as Parquet for reconciliation / learning
            for table in RAW_TABLES:
                target = new_lake / "raw" / f"{table}.parquet"
                con.execute(
                    f"COPY (SELECT * FROM raw_{table}) TO '{target.resolve()}' (FORMAT PARQUET)"
                )

            table_rows: dict[str, int] = {}
            for table in MARTS_TABLES:
                table_rows[table] = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                if table in PARTITION_COLUMNS:
                    target = new_lake / "marts" / table
                    part = ", ".join(PARTITION_COLUMNS[table])
                    con.execute(
                        f"COPY (SELECT * FROM {table}) TO '{target.resolve()}' "
                        f"(FORMAT PARQUET, PARTITION_BY ({part}))"
                    )
                else:
                    target = new_lake / "marts" / table / f"{table}.parquet"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    con.execute(
                        f"COPY (SELECT * FROM {table}) TO '{target.resolve()}' (FORMAT PARQUET)"
                    )
        finally:
            con.close()

        manifest = {
            "build_id": build_id,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tables": {
                table: {
                    "rows": table_rows[table],
                    **_file_stats(new_lake / "marts" / table),
                }
                for table in MARTS_TABLES
            },
            "raw": {table: _file_stats(new_lake / "raw" / f"{table}.parquet") for table in RAW_TABLES},
            "sources": sources,
        }
        (new_lake / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

        # Atomic directory swap; refresh views pointing at the new lake.
        if lake.exists():
            os.replace(lake, old_lake)
            swapped = True
        os.replace(new_lake, lake)
        refresh_views(catalog_db, lake, settings.duckdb_memory_limit)
    except Exception:
        if swapped:
            if lake.exists():
                shutil.rmtree(lake)
            os.replace(old_lake, lake)
        raise
    finally:
        for tmp in (new_lake, old_lake, staging_db):
            if tmp.is_dir():
                shutil.rmtree(tmp, ignore_errors=True)
            elif tmp.is_file():
                tmp.unlink(missing_ok=True)

    return {
        **manifest,
        "reseeded": need_seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
