"""Deterministic CTE-based SQL compiler for validated SemanticQuery objects.

Design rules:
  * Facts are aggregated inside one CTE each, joining only many-to-one dimensions.
  * Facts never SQL-join each other directly; aggregated CTEs meet via FULL OUTER JOIN
    on identical dimension keys, so no metric can be inflated by fan-out.
  * Every user-supplied value is bound as a ? parameter, never interpolated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag.semantic.model import ModelRegistry
from rag.semantic.query import Filter, SemanticQuery, SemanticValidationError

OP_SQL = {
    "eq": "=", "neq": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<=",
}


@dataclass(frozen=True)
class CompiledSQL:
    sql: str
    params: list[Any]
    display_sql: str
    facts: list[str]


def _filter_sql(flt: Filter, registry: ModelRegistry, fact: str, alias: str) -> tuple[str, list[Any]]:
    dim = registry.dimensions[flt.field]
    ds = dim.default_dataset
    assert ds is not None and dim.default_column is not None
    col = f"{alias}.{dim.default_column}" if ds == fact else f"t_{ds}.{dim.default_column}"
    if flt.op in ("in", "between"):
        vals = list(flt.value)
        if flt.op == "in":
            return f"{col} IN ({', '.join(['?'] * len(vals))})", vals
        return f"{col} BETWEEN ? AND ?", vals
    return f"{col} {OP_SQL[flt.op]} ?", [flt.value]


def _compile_fact_cte(
    q: SemanticQuery, registry: ModelRegistry, fact: str, base_metrics: list[str]
) -> tuple[str, list[Any]]:
    alias = f"t_{fact}"
    params: list[Any] = []
    mine = [m for m in base_metrics if registry.metrics[m].dataset == fact]

    needed_dim_datasets: list[str] = []
    for d in q.dimensions:
        if d == "period":
            continue
        ds = registry.dimension_dataset(d, fact)
        assert ds is not None
        if ds != fact and ds not in needed_dim_datasets:
            needed_dim_datasets.append(ds)
    for flt in q.filters:
        ds = registry.dimensions[flt.field].default_dataset
        assert ds is not None
        if ds != fact and ds not in needed_dim_datasets:
            needed_dim_datasets.append(ds)

    joins: list[str] = []
    for ds in needed_dim_datasets:
        path = registry.join_path(fact, ds)
        if not path:
            raise SemanticValidationError(f"No declared relationship from {fact} to {ds}")
        rel = path[0]
        joins.append(
            f"LEFT JOIN {registry.datasets[ds].table} AS t_{ds} "
            f"ON {alias}.{rel.from_column} = t_{ds}.{rel.to_column}"
        )

    group_exprs: list[str] = []
    for d in q.dimensions:
        if d == "period":
            assert q.time_grain is not None
            time_col = registry.dimensions["period"].fact_maps[fact]
            group_exprs.append(
                f"CAST(date_trunc('{q.time_grain}', {alias}.{time_col}) AS DATE) AS dim__{d}"
            )
        else:
            ds = registry.dimension_dataset(d, fact)
            assert ds is not None and registry.dimensions[d].default_column is not None
            group_exprs.append(f"t_{ds}.{registry.dimensions[d].default_column} AS dim__{d}")

    # Metric-scoped static YAML filters use aggregate FILTER (WHERE ...) so that
    # combining two metrics with different filters in one CTE never cross-contaminates them.
    metric_exprs = []
    for m in mine:
        metric = registry.metrics[m]
        assert metric.expr is not None
        expr = f"{metric.expr} FILTER (WHERE {metric.filter})" if metric.filter else metric.expr
        metric_exprs.append(f"{expr} AS m__{m}")

    where: list[str] = []
    if q.time_range:
        time_col = registry.datasets[fact].time_column
        assert time_col is not None
        where.append(
            f"{alias}.{time_col} >= CAST(? AS DATE) "
            f"AND {alias}.{time_col} < CAST(? AS DATE) + INTERVAL 1 DAY"
        )
        params.extend(q.time_range)
    for flt in q.filters:
        clause, vals = _filter_sql(flt, registry, fact, alias)
        where.append(clause)
        params.extend(vals)

    group_by = f"\nGROUP BY {', '.join(str(i) for i in range(1, len(q.dimensions) + 1))}" if q.dimensions else ""
    sql = (
        f"SELECT {', '.join(group_exprs + metric_exprs)}\n"
        f"FROM {registry.datasets[fact].table} AS {alias}\n"
        + ("\n".join(joins) + "\n" if joins else "")
        + ("WHERE " + "\n  AND ".join(where) if where else "")
        + group_by
    )
    return sql, params


def _combine_ctes(
    q: SemanticQuery, registry: ModelRegistry, facts: list[str], base_metrics: list[str]
) -> tuple[str, list[str]]:
    """Build combined CTE that aligns already-aggregated fact CTEs 1:1 on dimension keys."""
    if len(facts) == 1:
        return f"combined AS (SELECT * FROM agg_{facts[0]})", ["c"]

    aliases = [f"c{i + 1}" for i in range(len(facts))]
    dim_cols = []
    for d in q.dimensions:
        dim_cols.append(
            f"COALESCE({', '.join(f'{a}.dim__{d}' for a in aliases)}) AS dim__{d}"
        )

    metric_cols = []
    for m in base_metrics:
        owner = aliases[facts.index(registry.metrics[m].dataset)]
        ref = f"{owner}.m__{m}"
        metric_cols.append(
            f"COALESCE({ref}, 0) AS m__{m}" if registry.metrics[m].zero_fill else f"{ref} AS m__{m}"
        )

    lines = [f"FROM agg_{facts[0]} AS c1"]
    on_keys = (
        " AND ".join(f"c1.dim__{d} IS NOT DISTINCT FROM {{a}}.dim__{d}" for d in q.dimensions)
        if q.dimensions else "TRUE"
    )
    for idx, fact in enumerate(facts[1:], start=1):
        a = aliases[idx]
        lines.append(f"FULL OUTER JOIN agg_{fact} AS {a} ON {on_keys.format(a=a)}")

    combined = (
        "combined AS (\n"
        f"SELECT {', '.join(dim_cols + metric_cols)}\n"
        + "\n".join(lines)
        + "\n)"
    )
    return combined, ["c"]  # outer query selects from combined AS c


def _display_sql(sql: str, params: list[Any]) -> str:
    def lit(v: Any) -> str:
        if v is None:
            return "NULL"
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return str(v)
        return "'" + str(v).replace("'", "''") + "'"

    parts = iter(params)
    return "".join(ch if ch != "?" else lit(next(parts)) for ch in sql)


def compile_query(q: SemanticQuery, registry: ModelRegistry) -> CompiledSQL:
    base_metrics = registry.base_metrics(list(q.metrics))
    facts = q.involved_facts(registry)
    params: list[Any] = []
    ctes: list[str] = []

    for fact in facts:
        cte_sql, cte_params = _compile_fact_cte(q, registry, fact, base_metrics)
        ctes.append(f"agg_{fact} AS (\n{cte_sql}\n)")
        params.extend(cte_params)

    combined_sql, _ = _combine_ctes(q, registry, facts, base_metrics)
    ctes.append(combined_sql)

    outputs = [f"c.dim__{d} AS {d}" for d in q.dimensions]
    for m in q.metrics:
        metric = registry.metrics[m]
        if metric.is_ratio:
            assert metric.numerator and metric.denominator
            outputs.append(
                f"c.m__{metric.numerator} / NULLIF(c.m__{metric.denominator}, 0) AS {m}"
            )
        else:
            outputs.append(f"c.m__{m} AS {m}")

    order_terms = [f"{s.field} {s.direction.upper()}" for s in q.order_by]
    for d in q.dimensions:
        if d not in {s.field for s in q.order_by}:
            order_terms.append(f"{d} ASC")
    order_by = f"\nORDER BY {', '.join(order_terms)}" if order_terms else ""
    params.append(q.limit)

    sql = (
        "WITH " + ",\n".join(ctes)
        + "\nSELECT " + ", ".join(outputs)
        + "\nFROM combined AS c"
        + order_by
        + "\nLIMIT ?"
    )
    return CompiledSQL(sql=sql, params=params, display_sql=_display_sql(sql, params), facts=facts)
