"""M1: seed -> Parquet -> views, admin checks, atomic rebuild, pruning, signals."""

from __future__ import annotations

import csv
import hashlib

import duckdb
import pytest

from rag.dwh.admin import files, run_sql, status, verify
from rag.dwh.connection import connect_read
from rag.dwh.etl import build_dwh
from rag.dwh.paths import MARTS_TABLES, RAW_TABLES
from rag.dwh.seed import generate_seed_csvs, raw_schemas


def test_raw_schema_matches_generated_csv_headers(tmp_path):
    schemas = raw_schemas()
    sources = generate_seed_csvs(tmp_path / "seed")
    assert set(sources) == {
        "products.csv", "customers.csv", "orders.csv", "warranty_claims.csv"
    }
    for raw_name, cols in schemas.items():
        csv_name = raw_name.replace("raw_", "") + ".csv"
        with (tmp_path / "seed" / csv_name).open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        assert header == list(cols)


def test_seed_is_deterministic(tmp_path):
    a = generate_seed_csvs(tmp_path / "a", seed=42)
    b = generate_seed_csvs(tmp_path / "b", seed=42)
    assert a == b
    for name, digest in a.items():
        actual = hashlib.sha256((tmp_path / "a" / name).read_bytes()).hexdigest()
        assert actual == digest


def test_build_creates_parquet_and_views(tmp_settings, built_dwh):
    lake = tmp_settings.path(tmp_settings.dwh_root)
    assert built_dwh["build_id"]
    assert (lake / "manifest.json").is_file()
    assert built_dwh["tables"]["dim_products"]["rows"] == 12
    assert built_dwh["tables"]["dim_customers"]["rows"] == 800
    assert built_dwh["tables"]["fact_orders"]["rows"] == 4250
    assert built_dwh["tables"]["fact_warranty_claims"]["rows"] > 300

    for table in MARTS_TABLES:
        parquet_files = list((lake / "marts" / table).rglob("*.parquet"))
        assert parquet_files, f"no parquet for {table}"
    for table in RAW_TABLES:
        assert (lake / "raw" / f"{table}.parquet").is_file()

    con = connect_read(tmp_settings.path(tmp_settings.dwh_catalog_db))
    try:
        for view in [f"marts.{t}" for t in MARTS_TABLES] + [f"raw.{t}" for t in RAW_TABLES]:
            assert con.execute(f"SELECT COUNT(*) FROM {view}").fetchone()[0] >= 0
    finally:
        con.close()


def test_verify_status_and_files(tmp_settings, built_dwh):
    checks = verify(tmp_settings)
    assert checks and all(c.passed for c in checks), [c for c in checks if not c.passed]
    st = status(tmp_settings)
    assert st["build_id"] == built_dwh["build_id"]
    assert st["tables"]["marts.fact_orders"]["rows"] == 4250
    assert st["tables"]["raw.orders"]["files"] == 1

    infos = files(tmp_settings, "fact_orders")
    assert len(infos) == 12  # Hive-partitioned by (order_year, order_month)
    assert sum(i["rows"] for i in infos) == 4250
    with pytest.raises(ValueError):
        files(tmp_settings, "nonexistent")


def test_partition_pruning_and_filter_pushdown(tmp_settings, built_dwh):
    con = connect_read(tmp_settings.path(tmp_settings.dwh_catalog_db))
    try:
        plan = con.execute(
            "EXPLAIN SELECT COUNT(*) FROM marts.fact_orders "
            "WHERE order_year = 2025 AND order_month = 11"
        ).fetchall()[0][1]
        assert "Scanning Files: 1/12" in plan
        assert "order_month = 11" in plan
        date_plan = con.execute(
            "EXPLAIN SELECT COUNT(*) FROM marts.fact_orders "
            "WHERE order_date >= TIMESTAMP '2025-11-01' AND order_date < TIMESTAMP '2025-12-01'"
        ).fetchall()[0][1]
        assert "Filters:" in date_plan
    finally:
        con.close()


def test_read_only_connection_and_sql_guard(tmp_settings, built_dwh):
    con = connect_read(tmp_settings.path(tmp_settings.dwh_catalog_db))
    try:
        with pytest.raises((duckdb.IOException, duckdb.CatalogException, duckdb.PermissionException)):
            con.execute("INSERT INTO marts.dim_products DEFAULT VALUES")
    finally:
        con.close()
    with pytest.raises(ValueError, match="read-only"):
        run_sql(tmp_settings, "DROP VIEW marts.fact_orders")
    cols, rows = run_sql(tmp_settings, "SELECT COUNT(*) AS n FROM marts.fact_orders")
    assert cols == ["n"] and rows == [(4250,)]


def test_atomic_rebuild_leaves_no_temp_dirs(tmp_settings, tmp_path, built_dwh):
    seed_dir = tmp_path / "seed"
    before = status(tmp_settings)["build_id"]
    second = build_dwh(tmp_settings, reseed=True, seed_dir=seed_dir)
    assert second["build_id"] != before
    assert status(tmp_settings)["build_id"] == second["build_id"]
    assert all(c.passed for c in verify(tmp_settings))
    leftovers = [p.name for p in (tmp_settings.path(tmp_settings.dwh_root)).parent.iterdir()
                 if p.name.startswith(("lake.new_", "lake.old_", ".staging_"))]
    assert leftovers == []


def test_deliberate_business_signals(tmp_settings, built_dwh):
    con = connect_read(tmp_settings.path(tmp_settings.dwh_catalog_db))
    try:
        # EMEA enterprise Nov-Dec 2025 seasonal spike
        rev = con.execute(
            "SELECT SUM(o.net_revenue) FROM marts.fact_orders o "
            "JOIN marts.dim_customers c USING (customer_id) "
            "WHERE c.region = 'EMEA' AND c.segment = 'enterprise' "
            "AND o.order_date >= TIMESTAMP '2025-11-01' AND o.order_date < TIMESTAMP '2026-01-01'"
        ).fetchone()[0]
        assert rev > 0

        # XR-4 batch B2025-14 has strongly elevated OVERHEAT claim rate vs other XR-4 units
        rates = con.execute(
            "WITH xr_orders AS ("
            "  SELECT order_id, batch_code = 'B2025-14' AS is_recall "
            "  FROM marts.fact_orders WHERE product_id = 'XR-4' AND status = 'completed'"
            "), heat AS ("
            "  SELECT order_id FROM marts.fact_warranty_claims WHERE failure_code = 'OVERHEAT'"
            ") "
            "SELECT is_recall, COUNT(*) AS orders, "
            "       COUNT(h.order_id)::DOUBLE / COUNT(*) AS heat_rate "
            "FROM xr_orders o LEFT JOIN heat h USING (order_id) GROUP BY is_recall"
        ).fetchall()
        rate_map = {bool(r[0]): r[2] for r in rates}
        assert True in rate_map and False in rate_map
        assert rate_map[True] > 5 * rate_map[False]
    finally:
        con.close()
