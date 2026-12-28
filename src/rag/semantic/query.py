"""Validated structured semantic queries (never raw LLM-written SQL)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from rag.semantic.model import ALLOWED_GRAINS, ModelRegistry, SemanticModelError

ALLOWED_OPS = ("eq", "neq", "in", "gt", "gte", "lt", "lte", "between")
ALLOWED_KEYS = {"metrics", "dimensions", "filters", "time_grain", "time_range", "order_by", "limit"}


class SemanticValidationError(SemanticModelError):
    pass


@dataclass(frozen=True)
class Filter:
    field: str
    op: str
    value: Any


@dataclass(frozen=True)
class SortKey:
    field: str
    direction: str = "desc"


@dataclass(frozen=True)
class SemanticQuery:
    metrics: tuple[str, ...]
    dimensions: tuple[str, ...] = ()
    filters: tuple[Filter, ...] = ()
    time_grain: str | None = None
    time_range: tuple[str, str] | None = None
    order_by: tuple[SortKey, ...] = ()
    limit: int = 50

    def involved_facts(self, registry: ModelRegistry) -> list[str]:
        facts: list[str] = []
        for base in registry.base_metrics(list(self.metrics)):
            ds = registry.metrics[base].dataset
            assert ds is not None
            if ds not in facts:
                facts.append(ds)
        return facts

    @classmethod
    def from_dict(cls, data: dict[str, Any], registry: ModelRegistry) -> "SemanticQuery":
        if not isinstance(data, dict):
            raise SemanticValidationError("Query must be a JSON object")
        unknown = set(data) - ALLOWED_KEYS
        if unknown:
            raise SemanticValidationError(f"Unknown query field(s): {sorted(unknown)}")

        raw_metrics = data.get("metrics") or []
        if not isinstance(raw_metrics, list) or not raw_metrics:
            raise SemanticValidationError("'metrics' must be a non-empty list of metric names")
        metrics = tuple(raw_metrics)

        raw_dims = data.get("dimensions") or []
        if not isinstance(raw_dims, list) or any(not isinstance(d, str) for d in raw_dims):
            raise SemanticValidationError("'dimensions' must be a list of dimension names")
        dimensions = tuple(dict.fromkeys(raw_dims))

        raw_filters = data.get("filters") or []
        if not isinstance(raw_filters, list):
            raise SemanticValidationError("'filters' must be a list of {field, op, value} objects")
        filters = []
        for f in raw_filters:
            if not isinstance(f, dict) or not {"field", "op", "value"} <= set(f):
                raise SemanticValidationError("Each filter needs 'field', 'op', and 'value'")
            filters.append(Filter(str(f["field"]), str(f["op"]).lower(), f["value"]))

        time_grain = data.get("time_grain")
        if time_grain is not None:
            time_grain = str(time_grain).lower()

        tr = data.get("time_range")
        time_range = None
        if tr is not None:
            if not isinstance(tr, dict) or "start" not in tr or "end" not in tr:
                raise SemanticValidationError("'time_range' must be {start: 'YYYY-MM-DD', end: 'YYYY-MM-DD'}")
            try:
                start = date.fromisoformat(str(tr["start"]))
                end = date.fromisoformat(str(tr["end"]))
            except ValueError as exc:
                raise SemanticValidationError(f"Invalid time_range date: {exc}") from exc
            if len(str(tr["start"])) != 10 or len(str(tr["end"])) != 10:
                raise SemanticValidationError("time_range dates must use YYYY-MM-DD")
            if start > end:
                raise SemanticValidationError("time_range start must be <= end")
            time_range = (start.isoformat(), end.isoformat())

        raw_order = data.get("order_by") or []
        if not isinstance(raw_order, list):
            raise SemanticValidationError("'order_by' must be a list of {field, direction} objects")
        order_by = []
        for o in raw_order:
            if isinstance(o, str):
                parts = o.rsplit(":", 1)
                field, direction = parts[0], (parts[1] if len(parts) > 1 else "desc")
            elif isinstance(o, dict) and "field" in o:
                field, direction = o["field"], o.get("direction", "desc")
            else:
                raise SemanticValidationError("Each order_by entry needs 'field' (and optional 'direction')")
            direction = str(direction).lower()
            if direction not in ("asc", "desc"):
                raise SemanticValidationError(f"Invalid order direction '{direction}'; use asc or desc")
            order_by.append(SortKey(str(field), direction))

        limit = data.get("limit", 50)
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise SemanticValidationError("'limit' must be an integer")
        if not 1 <= limit <= 200:
            raise SemanticValidationError("'limit' must be between 1 and 200")

        q = cls(metrics, dimensions, tuple(filters), time_grain, time_range, tuple(order_by), limit)
        validate(q, registry)
        return q


def validate(q: SemanticQuery, registry: ModelRegistry) -> None:
    for m in q.metrics:
        if m not in registry.metrics:
            raise SemanticValidationError(
                f"Unknown metric '{m}'. Available: {', '.join(sorted(registry.metrics))}"
            )
    facts = q.involved_facts(registry)

    for d in q.dimensions:
        if d not in registry.dimensions:
            raise SemanticValidationError(
                f"Unknown dimension '{d}'. Available: {', '.join(sorted(registry.dimensions))}"
            )

    for d in q.dimensions:
        if not d == "period":
            dim = registry.dimensions[d]
            unavailable = [f for f in facts if registry.dimension_dataset(d, f) is None]
            if unavailable:
                allowed = dim.datasets if dim.datasets is not None else "all facts"
                raise SemanticValidationError(
                    f"Dimension '{d}' is not available on {unavailable} "
                    f"(available on: {allowed}). Split into separate queries."
                )

    if "period" in q.dimensions:
        if q.time_grain not in ALLOWED_GRAINS:
            raise SemanticValidationError(
                f"'period' requires time_grain in {list(ALLOWED_GRAINS)}"
            )
    elif q.time_grain is not None:
        raise SemanticValidationError("time_grain requires 'period' in dimensions")

    period_maps = registry.dimensions["period"].fact_maps
    for f in facts:
        if f not in period_maps:
            raise SemanticValidationError(f"No time column mapped for fact '{f}'")

    for flt in q.filters:
        if flt.field not in registry.dimensions:
            raise SemanticValidationError(
                f"Filter field '{flt.field}' must be a dimension. "
                "Post-aggregation metric filters are not supported."
            )
        if flt.field == "period":
            raise SemanticValidationError("Use 'time_range' to filter by period, not a period filter")
        if flt.op not in ALLOWED_OPS:
            raise SemanticValidationError(f"Unknown filter operator '{flt.op}'. Use {list(ALLOWED_OPS)}")
        unavailable = [f for f in facts if registry.dimension_dataset(flt.field, f) is None]
        if unavailable:
            raise SemanticValidationError(
                f"Filter '{flt.field}' does not apply to {unavailable}; split into separate queries."
            )
        _validate_filter_value(flt)

    aliases = set(q.metrics) | set(q.dimensions)
    for s in q.order_by:
        if s.field not in aliases:
            raise SemanticValidationError(
                f"order_by field '{s.field}' must be among requested metrics/dimensions"
            )
    return None


def _validate_filter_value(flt: Filter) -> None:
    v = flt.value
    if flt.op in ("eq", "neq", "gt", "gte", "lt", "lte"):
        if isinstance(v, (list, tuple, dict)) or v is None:
            raise SemanticValidationError(f"Filter '{flt.field}' with op '{flt.op}' needs a scalar value")
    elif flt.op == "in":
        if not isinstance(v, (list, tuple)) or not v:
            raise SemanticValidationError(f"Filter '{flt.field}' with op 'in' needs a non-empty list")
    elif flt.op == "between":
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise SemanticValidationError(f"Filter '{flt.field}' with op 'between' needs [low, high]")
