"""M2: YAML model loading, validation, and live DuckDB schema checks."""

from __future__ import annotations

import pytest

from rag.config import load_settings
from rag.dwh.connection import connect_read
from rag.semantic.model import (
    MODEL_PATH,
    SemanticModelError,
    load_model,
    validate_against_duckdb,
)
from rag.semantic.query import SemanticQuery, SemanticValidationError


@pytest.fixture
def reg():
    return load_model(MODEL_PATH)


def test_model_loads_and_expands_ratios(reg):
    assert len(reg.datasets) == 4
    assert len(reg.metrics) == 10
    assert reg.base_metrics(["revenue", "warranty_claim_rate"]) == [
        "revenue", "claim_count", "units_sold"
    ]
    assert reg.join_path("fact_orders", "dim_products")
    assert reg.join_path("fact_orders", "fact_warranty_claims") is None


def test_model_checks_live_views(tmp_settings, built_dwh, reg):
    con = connect_read(tmp_settings.path(tmp_settings.dwh_catalog_db))
    try:
        # tmp catalog has same schema/table names as model.yaml
        assert validate_against_duckdb(reg, con) == []
    finally:
        con.close()


@pytest.mark.parametrize("edit", [
    lambda t: t.replace("version: 1", "version: 2"),
    lambda t: t.replace("expr: \"SUM(net_revenue)\"", "expr: \"SUM(no_such_column)\""),
    lambda t: t.replace("from: fact_orders.product_id", "from: dim_customers.customer_id"),
    lambda t: t.replace("numerator: claim_count", "numerator: warranty_claim_rate"),
])
def test_model_rejects_invalid_yaml(tmp_path, edit):
    text = edit(MODEL_PATH.read_text(encoding="utf-8"))
    p = tmp_path / "model.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(SemanticModelError):
        load_model(p)


def test_query_validation_rules(reg):
    good = {
        "metrics": ["revenue"],
        "dimensions": ["region", "period"],
        "time_grain": "month",
        "time_range": {"start": "2025-07-01", "end": "2026-06-30"},
        "filters": [{"field": "segment", "op": "in", "value": ["enterprise", "smb"]}],
        "order_by": [{"field": "revenue", "direction": "desc"}],
        "limit": 20,
    }
    q = SemanticQuery.from_dict(good, reg)
    assert q.limit == 20 and q.time_grain == "month"

    bad_cases = [
        ({**good, "bogus": 1}, "Unknown query field"),
        ({**good, "metrics": ["no_metric"]}, "Unknown metric"),
        ({**good, "dimensions": ["no_dim"]}, "Unknown dimension"),
        ({**good, "dimensions": ["failure_code"]}, "not available"),
        ({**good, "metrics": ["revenue", "claim_count"], "dimensions": ["channel"]}, "not available"),
        ({**good, "metrics": ["revenue", "claim_count"],
          "filters": [{"field": "channel", "op": "eq", "value": "online"}]}, "does not apply"),
        ({**good, "dimensions": ["period"], "time_grain": None}, "requires time_grain"),
        ({**good, "dimensions": ["region"], "time_grain": "day"}, "requires 'period'"),
        ({**good, "time_grain": "fortnight"}, "requires time_grain"),
        ({**good, "time_range": {"start": "2026-06-30", "end": "2025-07-01"}}, "start must be <= end"),
        ({**good, "time_range": {"start": "bad", "end": "2026-06-30"}}, "Invalid time_range"),
        ({**good, "filters": [{"field": "revenue", "op": "gt", "value": 10}]}, "must be a dimension"),
        ({**good, "filters": [{"field": "period", "op": "eq", "value": "2025-01-01"}]}, "time_range"),
        ({**good, "filters": [{"field": "region", "op": "like", "value": "E%"}]}, "Unknown filter operator"),
        ({**good, "filters": [{"field": "region", "op": "in", "value": []}]}, "non-empty list"),
        ({**good, "filters": [{"field": "region", "op": "between", "value": [1]}]}, r"\[low, high\]"),
        ({**good, "order_by": [{"field": "unknown", "direction": "asc"}]}, "order_by field"),
        ({**good, "limit": 500}, "between 1 and 200"),
    ]
    for data, msg in bad_cases:
        with pytest.raises(SemanticValidationError, match=msg):
            SemanticQuery.from_dict(data, reg)
