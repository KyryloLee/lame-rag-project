"""Read-only DWH inspection and data-quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag.config import Settings
from rag.dwh.connection import connect_read
from rag.dwh.etl import _file_stats
from rag.dwh.paths import MARTS_TABLES, RAW_TABLES, marts_glob, raw_glob, read_manifest

ALLOWED_SQL_PREFIXES = ("SELECT", "WITH", "SHOW", "DESCRIBE", "EXPLAIN", "PRAGMA")


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def _open_catalog(settings: Settings):
    db = settings.path(settings.dwh_catalog_db)
    if not db.is_file():
        raise RuntimeError("DWH catalog not found. Run `rag dwh build` first.")
    return connect_read(db, settings.duckdb_memory_limit)


def status(settings: Settings) -> dict:
    lake = settings.path(settings.dwh_root)
    manifest = read_manifest(settings)
    con = _open_catalog(settings)
    try:
        tables = {}
        for name in MARTS_TABLES + RAW_TABLES:
            schema, table = name if "." in name else ("raw" if name in RAW_TABLES else "marts", name)
            view = f"{schema}.{table}"
            count = con.execute(f"SELECT COUNT(*) FROM {view}").fetchone()[0]
            entry: dict = {"rows": count}
            if table in ("fact_orders", "orders"):
                lo, hi = con.execute(f"SELECT MIN(order_date), MAX(order_date) FROM {view}").fetchone()
                entry["date_min"], entry["date_max"] = str(lo), str(hi)
            if table in ("fact_warranty_claims", "warranty_claims"):
                lo, hi = con.execute(f"SELECT MIN(claim_date), MAX(claim_date) FROM {view}").fetchone()
                entry["date_min"], entry["date_max"] = str(lo), str(hi)
            if table in MARTS_TABLES:
                entry.update(_file_stats(lake / "marts" / table))
            else:
                entry.update(_file_stats(lake / "raw" / f"{table}.parquet"))
            tables[view] = entry
        return {
            "build_id": manifest.get("build_id", ""),
            "built_at": manifest.get("built_at", ""),
            "tables": tables,
        }
    finally:
        con.close()


def files(settings: Settings, table: str) -> list[dict]:
    lake = settings.path(settings.dwh_root)
    if table in MARTS_TABLES:
        pattern = marts_glob(lake, table)
    elif table in RAW_TABLES:
        pattern = raw_glob(lake, table)
    else:
        raise ValueError(f"Unknown table '{table}'. Valid: {', '.join(MARTS_TABLES + RAW_TABLES)}")
    con = _open_catalog(settings)
    try:
        rows = con.execute(
            "SELECT file_name, num_rows, num_row_groups, file_size_bytes "
            f"FROM parquet_file_metadata('{pattern}') ORDER BY file_name"
        ).fetchall()
        return [
            {
                "file": str(Path(r[0]).relative_to(lake.resolve())),
                "rows": r[1],
                "row_groups": r[2],
                "bytes": r[3],
            }
            for r in rows
        ]
    finally:
        con.close()


def verify(settings: Settings) -> list[CheckResult]:
    checks: list[CheckResult] = []
    con = _open_catalog(settings)
    try:
        def scalar(sql: str):
            return con.execute(sql).fetchone()[0]

        for view in [f"marts.{t}" for t in MARTS_TABLES] + [f"raw.{t}" for t in RAW_TABLES]:
            n = scalar(f"SELECT COUNT(*) FROM {view}")
            checks.append(CheckResult(f"view {view} readable", n >= 0, f"{n} rows"))

        for table, pk in [
            ("dim_products", "product_id"),
            ("dim_customers", "customer_id"),
            ("fact_orders", "order_id"),
            ("fact_warranty_claims", "claim_id"),
        ]:
            dups = scalar(f"SELECT COUNT(*) - COUNT(DISTINCT {pk}) FROM marts.{table}")
            checks.append(CheckResult(f"marts.{table} PK unique ({pk})", dups == 0, f"{dups} duplicates"))

        fk_checks = [
            ("fact_orders.customer_id", "SELECT COUNT(*) FROM marts.fact_orders f "
             "LEFT JOIN marts.dim_customers d ON d.customer_id = f.customer_id WHERE d.customer_id IS NULL"),
            ("fact_orders.product_id", "SELECT COUNT(*) FROM marts.fact_orders f "
             "LEFT JOIN marts.dim_products d ON d.product_id = f.product_id WHERE d.product_id IS NULL"),
            ("fact_warranty_claims.customer_id", "SELECT COUNT(*) FROM marts.fact_warranty_claims f "
             "LEFT JOIN marts.dim_customers d ON d.customer_id = f.customer_id WHERE d.customer_id IS NULL"),
            ("fact_warranty_claims.product_id", "SELECT COUNT(*) FROM marts.fact_warranty_claims f "
             "LEFT JOIN marts.dim_products d ON d.product_id = f.product_id WHERE d.product_id IS NULL"),
            ("fact_warranty_claims.order_id", "SELECT COUNT(*) FROM marts.fact_warranty_claims f "
             "LEFT JOIN marts.fact_orders o ON o.order_id = f.order_id WHERE o.order_id IS NULL"),
        ]
        for label, sql in fk_checks:
            orphans = scalar(sql)
            checks.append(CheckResult(f"FK {label}", orphans == 0, f"{orphans} orphan rows"))

        neg = (
            scalar("SELECT COUNT(*) FROM marts.fact_orders "
                   "WHERE quantity < 0 OR net_revenue < 0 OR cost < 0 OR discount_amount < 0")
            + scalar("SELECT COUNT(*) FROM marts.fact_warranty_claims "
                     "WHERE repair_cost < 0 OR resolution_days < 0")
        )
        checks.append(CheckResult("non-negative measures", neg == 0, f"{neg} invalid rows"))

        marts_rev = scalar("SELECT ROUND(SUM(net_revenue), 2) FROM marts.fact_orders WHERE status = 'completed'")
        raw_rev = scalar("SELECT ROUND(SUM(quantity * unit_price - discount_amount), 2) "
                         "FROM raw.orders WHERE status = 'completed'")
        checks.append(CheckResult("revenue marts == raw", abs(marts_rev - raw_rev) < 1e-6,
                                  f"marts={marts_rev}, raw={raw_rev}"))
        for marts_table, raw_table in [("fact_orders", "orders"), ("fact_warranty_claims", "warranty_claims")]:
            a = scalar(f"SELECT COUNT(*) FROM marts.{marts_table}")
            b = scalar(f"SELECT COUNT(*) FROM raw.{raw_table}")
            checks.append(CheckResult(f"row count {marts_table} == {raw_table}", a == b,
                                      f"marts={a}, raw={b}"))
    finally:
        con.close()
    return checks


def run_sql(settings: Settings, query: str) -> tuple[list[str], list[tuple]]:
    stripped = query.strip().rstrip(";").lstrip("(").strip()
    first = stripped.split(None, 1)[0].upper() if stripped else ""
    if first not in ALLOWED_SQL_PREFIXES:
        raise ValueError("Only read-only statements are allowed (SELECT/WITH/SHOW/DESCRIBE/EXPLAIN/PRAGMA).")
    con = _open_catalog(settings)
    try:
        cur = con.execute(stripped)
        return [d[0] for d in cur.description], cur.fetchall()
    finally:
        con.close()
