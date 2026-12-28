"""Compact LLM-facing semantic catalog spec (~600 tokens) and allowed-value lookup."""

from __future__ import annotations

from rag.config import Settings
from rag.dwh.connection import connect_read
from rag.dwh.paths import read_manifest
from rag.semantic.model import ModelRegistry
from rag.semantic.query import ALLOWED_OPS

LOW_CARDINALITY_DIMS = (
    "region", "segment", "channel", "product_category", "failure_code",
    "policy_code", "bulletin_code", "product_id",
)


def distinct_values(settings: Settings, registry: ModelRegistry) -> dict[str, list[str]]:
    """Fetch actual allowed values for low-cardinality dimensions (cached by build_id)."""
    manifest = read_manifest(settings)
    cache_key = manifest.get("build_id", "")
    cache_path = settings.path("data/index") / f"semantic_values_{cache_key}.json"
    if cache_key and cache_path.is_file():
        import json
        return json.loads(cache_path.read_text(encoding="utf-8"))

    con = connect_read(
        settings.path(settings.dwh_catalog_db), settings.duckdb_memory_limit
    )
    values: dict[str, list[str]] = {}
    try:
        for dim_name in LOW_CARDINALITY_DIMS:
            if dim_name not in registry.dimensions:
                continue
            dim = registry.dimensions[dim_name]
            if dim.default_dataset is None or dim.default_column is None:
                continue
            table = registry.datasets[dim.default_dataset].table
            rows = con.execute(
                f"SELECT DISTINCT {dim.default_column} FROM {table} "
                f"WHERE {dim.default_column} IS NOT NULL ORDER BY 1 LIMIT 25"
            ).fetchall()
            vals = [str(r[0]) for r in rows]
            if vals:
                values[dim_name] = vals
    finally:
        con.close()
    if cache_key:
        import json
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    return values


def catalog_spec(registry: ModelRegistry, allowed_values: dict[str, list[str]] | None = None) -> str:
    allowed_values = allowed_values or {}
    lines = ["SEMANTIC CATALOG (Northstar Robotics DWH)"]
    lines.append("METRICS (name [fact]: formula):")
    for name, m in registry.metrics.items():
        if m.is_ratio:
            lines.append(f"  - {name} [ratio]: {m.numerator} / {m.denominator}")
        else:
            filt = f" where {m.filter}" if m.filter else ""
            lines.append(f"  - {name} [{m.dataset}]: {m.expr}{filt}")
    lines.append("DIMENSIONS (name [compatible facts]):")
    for name, d in registry.dimensions.items():
        if d.time:
            lines.append(f"  - period [time, grains: {', '.join(d.grains)}]; use time_range for filtering")
        else:
            scope = ",".join(d.datasets) if d.datasets else "all facts"
            vals = f"; values: {', '.join(allowed_values[name][:15])}" if name in allowed_values else ""
            lines.append(f"  - {name} [{scope}]{vals}")
    lines.append(f"FILTER OPS: {', '.join(ALLOWED_OPS)}; filters apply to dimensions only.")
    lines.append("time_range: {start: 'YYYY-MM-DD', end: 'YYYY-MM-DD'} (inclusive); "
                 "omit it unless the user asks for a specific date range.")
    lines.append("period requires time_grain in [day, week, month, quarter, year].")
    lines.append("Only set time_grain when 'period' is in dimensions; "
                 "never set time_grain without 'period'.")
    lines.append("Do NOT write SQL. Output one JSON object:")
    lines.append('{"metrics":["revenue"],"dimensions":["region","period"],"time_grain":"month",'
                 '"time_range":{"start":"2025-07-01","end":"2026-06-30"},'
                 '"filters":[{"field":"segment","op":"eq","value":"enterprise"}],'
                 '"order_by":[{"field":"revenue","direction":"desc"}],"limit":20}')
    return "\n".join(lines)
