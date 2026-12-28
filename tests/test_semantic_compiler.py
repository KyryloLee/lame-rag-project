"""M2: golden semantic-compiler results, CTE safety, parameter binding, display SQL."""

from __future__ import annotations

import pytest

from rag.dwh.connection import connect_read
from rag.semantic.compiler import compile_query
from rag.semantic.engine import SemanticLayer
from rag.semantic.model import MODEL_PATH, load_model
from rag.semantic.query import SemanticQuery


def rows_close(actual, expected, tol: float = 1e-6):
    assert len(actual) == len(expected), f"row count {len(actual)} != {len(expected)}"
    a = sorted(actual, key=lambda r: tuple("" if v is None else str(v) for v in r))
    b = sorted(expected, key=lambda r: tuple("" if v is None else str(v) for v in r))
    for ra, rb in zip(a, b):
        assert len(ra) == len(rb)
        for va, vb in zip(ra, rb):
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                assert abs(va - vb) <= tol, f"{va} != {vb}"
            else:
                assert va == vb, f"{va} != {vb}"


def ref_query(tmp_settings, sql: str):
    con = connect_read(tmp_settings.path(tmp_settings.dwh_catalog_db))
    try:
        cur = con.execute(sql)
        return [d[0] for d in cur.description], cur.fetchall()
    finally:
        con.close()


@pytest.fixture
def layer(tmp_settings, built_dwh):
    return SemanticLayer(tmp_settings, load_model(MODEL_PATH))


def test_single_fact_dimensions_filters_time_range(tmp_settings, layer):
    q = SemanticQuery.from_dict({
        "metrics": ["revenue", "order_count", "avg_order_value"],
        "dimensions": ["region", "period"],
        "time_grain": "month",
        "time_range": {"start": "2025-11-01", "end": "2025-12-31"},
        "filters": [{"field": "segment", "op": "eq", "value": "enterprise"}],
        "limit": 200,
    }, layer.registry)
    got = layer.execute(q)
    cols, expected = ref_query(tmp_settings, """
        SELECT c.region AS region, CAST(date_trunc('month', o.order_date) AS DATE) AS period,
               SUM(o.net_revenue) AS revenue, COUNT(DISTINCT o.order_id) AS order_count,
               SUM(o.net_revenue) / NULLIF(COUNT(DISTINCT o.order_id), 0) AS avg_order_value
        FROM marts.fact_orders o
        JOIN marts.dim_customers c ON c.customer_id = o.customer_id
        WHERE o.status = 'completed' AND c.segment = 'enterprise'
          AND o.order_date >= TIMESTAMP '2025-11-01' AND o.order_date < TIMESTAMP '2026-01-01'
        GROUP BY 1, 2
        LIMIT 200
    """)
    assert list(got.columns) == cols
    rows_close(got.rows, expected)


def test_cross_fact_ratio_no_fanout(tmp_settings, layer):
    q = SemanticQuery.from_dict({
        "metrics": ["revenue", "warranty_claim_rate"],
        "dimensions": ["product_id", "period"],
        "time_grain": "quarter",
        "limit": 200,
    }, layer.registry)
    got = layer.execute(q)
    cols, expected = ref_query(tmp_settings, """
        WITH ord AS (
            SELECT p.product_id, CAST(date_trunc('quarter', o.order_date) AS DATE) AS period,
                   SUM(o.quantity) AS units_sold, SUM(o.net_revenue) AS revenue
            FROM marts.fact_orders o JOIN marts.dim_products p USING (product_id)
            WHERE o.status = 'completed' GROUP BY 1, 2
        ), clm AS (
            SELECT p.product_id, CAST(date_trunc('quarter', c.claim_date) AS DATE) AS period,
                   COUNT(DISTINCT c.claim_id) AS claim_count
            FROM marts.fact_warranty_claims c JOIN marts.dim_products p USING (product_id)
            GROUP BY 1, 2
        )
        SELECT COALESCE(ord.product_id, clm.product_id) AS product_id,
               COALESCE(ord.period, clm.period) AS period,
               COALESCE(ord.revenue, 0) AS revenue,
               COALESCE(clm.claim_count, 0) / NULLIF(COALESCE(ord.units_sold, 0), 0) AS warranty_claim_rate
        FROM ord FULL OUTER JOIN clm
          ON ord.product_id IS NOT DISTINCT FROM clm.product_id
         AND ord.period IS NOT DISTINCT FROM clm.period
        LIMIT 200
    """)
    assert list(got.columns) == cols
    rows_close(got.rows, expected)


def test_grand_total_ratios_and_policy_metric(tmp_settings, layer):
    q = SemanticQuery.from_dict({
        "metrics": ["revenue", "claim_count", "avg_order_value", "gross_margin_pct",
                    "eligible_registration_orders"],
        "limit": 10,
    }, layer.registry)
    got = layer.execute(q)
    _, expected = ref_query(tmp_settings, """
        SELECT SUM(o.net_revenue) AS revenue,
               (SELECT COUNT(DISTINCT claim_id) FROM marts.fact_warranty_claims) AS claim_count,
               SUM(o.net_revenue) / NULLIF(COUNT(DISTINCT o.order_id), 0) AS avg_order_value,
               SUM(o.net_revenue - o.cost) / NULLIF(SUM(o.net_revenue), 0) AS gross_margin_pct,
               COUNT(DISTINCT CASE WHEN o.warranty_registered_at IS NOT NULL
                    AND date_diff('day', o.order_date, o.warranty_registered_at) <= 30
                    THEN o.order_id END) AS eligible_registration_orders
        FROM marts.fact_orders o
        WHERE o.status = 'completed'
    """)
    assert got.row_count == 1
    rows_close(got.rows, expected)


def test_avg_repair_cost_not_zero_filled(tmp_settings, layer):
    q = SemanticQuery.from_dict({
        "metrics": ["avg_repair_cost"],
        "dimensions": ["failure_code"],
        "limit": 50,
    }, layer.registry)
    got = layer.execute(q)
    _, expected = ref_query(tmp_settings, """
        SELECT failure_code, AVG(repair_cost) FROM marts.fact_warranty_claims
        GROUP BY failure_code LIMIT 50
    """)
    rows_close(got.rows, expected)
    assert all(v is not None for _, v in got.rows)


def test_null_dimension_key_does_not_duplicate_rows(layer):
    q = SemanticQuery.from_dict({
        "metrics": ["revenue", "claim_count"],
        "dimensions": ["bulletin_code"],
        "limit": 50,
    }, layer.registry)
    got = layer.execute(q)
    null_rows = [r for r in got.rows if r[0] is None]
    assert len(null_rows) == 1


def test_sql_injection_is_bound_as_parameter(layer):
    payload = "EMEA' OR 1=1 --"
    q = SemanticQuery.from_dict({
        "metrics": ["revenue"],
        "dimensions": ["region"],
        "filters": [{"field": "region", "op": "eq", "value": payload}],
        "limit": 10,
    }, layer.registry)
    got = layer.execute(q)
    compiled = compile_query(q, layer.registry)
    assert got.row_count == 0
    assert "1=1" not in compiled.sql
    assert compiled.sql.count("?") == len(compiled.params)
    assert "EMEA'' OR 1=1 --" in got.sql  # safely escaped in display form only


def test_display_sql_matches_compiled_params(layer):
    q = SemanticQuery.from_dict({
        "metrics": ["revenue"],
        "dimensions": ["product_category", "period"],
        "time_grain": "year",
        "time_range": {"start": "2025-01-01", "end": "2026-12-31"},
        "filters": [{"field": "segment", "op": "in", "value": ["smb", "enterprise"]}],
        "limit": 15,
    }, layer.registry)
    compiled = compile_query(q, layer.registry)
    assert compiled.sql.count("?") == len(compiled.params)
    rendered = compiled.sql
    for p in compiled.params:
        lit = str(p) if isinstance(p, (int, float)) else "'" + str(p).replace("'", "''") + "'"
        rendered = rendered.replace("?", lit, 1)
    assert rendered == compiled.display_sql
    assert "?" not in compiled.display_sql


def test_order_by_and_limit_are_deterministic(layer):
    data = {
        "metrics": ["revenue"], "dimensions": ["region"],
        "order_by": [{"field": "revenue", "direction": "desc"}], "limit": 2,
    }
    a = layer.execute(SemanticQuery.from_dict(data, layer.registry))
    b = layer.execute(SemanticQuery.from_dict(data, layer.registry))
    assert a.rows == b.rows
    assert a.truncated is True
    assert a.rows[0][1] >= a.rows[1][1]
