"""Load and validate semantic/model.yaml into a typed ModelRegistry."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rag.config import ROOT

MODEL_PATH = ROOT / "semantic" / "model.yaml"
ALLOWED_GRAINS = ("day", "week", "month", "quarter", "year")
IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")
SQL_IDENT = re.compile(r"\b[a-z_][a-z0-9_]*\b")
SQL_KEYWORDS = {
    "sum", "count", "avg", "min", "max", "distinct", "date_diff", "day", "month", "year",
    "and", "or", "not", "is", "null", "true", "false", "case", "when", "then", "else", "end",
    "between", "in", "like", "cast", "as", "date", "timestamp", "interval", "round",
    "coalesce", "nullif", "abs", "filter", "where", "select", "from",
}


class SemanticModelError(ValueError):
    pass


@dataclass(frozen=True)
class Dataset:
    name: str
    table: str
    primary_key: str
    columns: tuple[str, ...]
    time_column: str | None = None

    @property
    def is_fact(self) -> bool:
        return self.time_column is not None


@dataclass(frozen=True)
class Relationship:
    name: str
    from_dataset: str
    from_column: str
    to_dataset: str
    to_column: str


@dataclass(frozen=True)
class Dimension:
    name: str
    label: str
    time: bool
    grains: tuple[str, ...]
    default_dataset: str | None
    default_column: str | None
    fact_maps: dict[str, str]
    datasets: tuple[str, ...] | None  # scoped fact availability, None = all facts

    @property
    def is_scoped(self) -> bool:
        return self.datasets is not None


@dataclass(frozen=True)
class Metric:
    name: str
    description: str
    dataset: str | None = None
    expr: str | None = None
    filter: str | None = None
    zero_fill: bool = True
    numerator: str | None = None
    denominator: str | None = None

    @property
    def is_ratio(self) -> bool:
        return self.numerator is not None


@dataclass(frozen=True)
class ModelRegistry:
    version: int
    catalog_schema: str
    datasets: dict[str, Dataset]
    relationships: dict[str, Relationship]
    dimensions: dict[str, Dimension]
    metrics: dict[str, Metric]

    def base_metrics(self, names: list[str]) -> list[str]:
        """Expand requested metrics into ordered unique base metric names."""
        out: list[str] = []
        for name in names:
            m = self.metrics[name]
            if m.is_ratio:
                for dep in (m.numerator, m.denominator):
                    assert dep is not None
                    if self.metrics[dep].is_ratio:
                        raise SemanticModelError(f"Nested ratios are not supported ({name} -> {dep})")
                    if dep not in out:
                        out.append(dep)
            elif name not in out:
                out.append(name)
        return out

    def dimension_dataset(self, dim_name: str, fact: str) -> str | None:
        """Return the dataset holding a dimension's column for a given fact, or None if unavailable."""
        dim = self.dimensions[dim_name]
        if dim.time:
            return fact if fact in dim.fact_maps else None
        if dim.datasets is not None and fact not in dim.datasets:
            return None
        assert dim.default_dataset is not None
        if fact == dim.default_dataset:
            return fact
        if self.join_path(fact, dim.default_dataset) is None:
            return None
        return dim.default_dataset

    def join_path(self, fact: str, dim_dataset: str) -> list[Relationship] | None:
        """Find a declared many-to-one path from a fact to a dimension dataset (BFS)."""
        if fact == dim_dataset:
            return []
        queue: list[tuple[str, list[Relationship]]] = [(fact, [])]
        seen = {fact}
        while queue:
            current, path = queue.pop(0)
            for rel in self.relationships.values():
                if rel.from_dataset == current and rel.to_dataset not in seen:
                    new_path = path + [rel]
                    if rel.to_dataset == dim_dataset:
                        return new_path
                    seen.add(rel.to_dataset)
                    queue.append((rel.to_dataset, new_path))
        return None


def _check_expr(expr: str, dataset: Dataset) -> None:
    if ";" in expr or "--" in expr or "/*" in expr:
        raise SemanticModelError(f"Unsafe characters in expression: {expr}")
    stripped = re.sub(r"'[^']*'", "'?'", expr)
    tokens = set(SQL_IDENT.findall(stripped.lower())) - SQL_KEYWORDS
    unknown = sorted(tokens - set(dataset.columns))
    if unknown:
        raise SemanticModelError(
            f"Unknown column(s) {unknown} in expression '{expr}' on dataset {dataset.name}"
        )


def load_model(path: Path = MODEL_PATH) -> ModelRegistry:
    if not path.is_file():
        raise SemanticModelError(f"Semantic model not found: {path}")
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise SemanticModelError("model.yaml must declare version: 1")

    for section in ("datasets", "dimensions", "metrics"):
        for key in (raw.get(section) or {}):
            if not IDENT.match(str(key)):
                raise SemanticModelError(f"Invalid identifier '{key}' in {section}")

    datasets: dict[str, Dataset] = {}
    for name, cfg in (raw.get("datasets") or {}).items():
        cols = tuple(cfg["columns"])
        pk = cfg["primary_key"]
        if pk not in cols:
            raise SemanticModelError(f"Dataset {name}: primary_key '{pk}' not in columns")
        datasets[name] = Dataset(
            name=name, table=cfg["table"], primary_key=pk,
            columns=cols, time_column=cfg.get("time_column"),
        )
    facts = {n for n, d in datasets.items() if d.is_fact}
    dims_ds = set(datasets) - facts

    relationships: dict[str, Relationship] = {}
    for cfg in raw.get("relationships") or []:
        from_ds, from_col = cfg["from"].split(".", 1)
        to_ds, to_col = cfg["to"].split(".", 1)
        if from_ds not in facts or to_ds not in dims_ds:
            raise SemanticModelError(
                f"Relationship {cfg['name']} must point from a fact to a dimension dataset"
            )
        if from_col not in datasets[from_ds].columns or to_col not in datasets[to_ds].columns:
            raise SemanticModelError(f"Relationship {cfg['name']} references an unknown column")
        if to_col != datasets[to_ds].primary_key:
            raise SemanticModelError(
                f"Relationship {cfg['name']} must join to the dimension primary key "
                f"({to_ds}.{datasets[to_ds].primary_key})"
            )
        relationships[cfg["name"]] = Relationship(cfg["name"], from_ds, from_col, to_ds, to_col)

    dimensions: dict[str, Dimension] = {}
    for name, cfg in (raw.get("dimensions") or {}).items():
        mapping = cfg["map"]
        is_time = bool(cfg.get("time", False))
        grains = tuple(cfg.get("grains", []))
        if is_time:
            fact_maps = {}
            for fact, m in mapping.items():
                if fact not in facts or m["column"] not in datasets[fact].columns:
                    raise SemanticModelError(f"Dimension {name}: invalid time map for {fact}")
                fact_maps[fact] = m["column"]
            dimensions[name] = Dimension(name, cfg.get("label", name), True, grains, None, None,
                                         fact_maps, None)
            if not grains or not set(grains) <= set(ALLOWED_GRAINS):
                raise SemanticModelError(f"Dimension {name}: invalid grains {grains}")
        else:
            default = mapping["default"]
            ds, col = default["dataset"], default["column"]
            if ds not in datasets or col not in datasets[ds].columns:
                raise SemanticModelError(f"Dimension {name}: invalid default map {default}")
            scoped = tuple(mapping["datasets"]) if "datasets" in mapping else None
            if scoped is not None and not set(scoped) <= facts:
                raise SemanticModelError(f"Dimension {name}: scoped datasets must be facts")
            dimensions[name] = Dimension(name, cfg.get("label", name), False, (), ds, col,
                                         {}, scoped)

    metrics: dict[str, Metric] = {}
    for name, cfg in (raw.get("metrics") or {}).items():
        desc = cfg.get("description", "")
        if "ratio" in cfg:
            r = cfg["ratio"]
            metrics[name] = Metric(
                name=name, description=desc,
                numerator=r["numerator"], denominator=r["denominator"],
            )
        else:
            ds = cfg["dataset"]
            if ds not in facts:
                raise SemanticModelError(f"Metric {name}: dataset '{ds}' is not a fact")
            expr, filt = cfg["expr"], cfg.get("filter")
            _check_expr(expr, datasets[ds])
            if filt:
                _check_expr(filt, datasets[ds])
            metrics[name] = Metric(
                name=name, description=desc, dataset=ds, expr=expr, filter=filt,
                zero_fill=bool(cfg.get("zero_fill", True)),
            )

    for name, m in metrics.items():
        if m.is_ratio:
            for dep in (m.numerator, m.denominator):
                if dep not in metrics:
                    raise SemanticModelError(f"Ratio metric {name} references unknown metric {dep}")
                if metrics[dep].is_ratio:
                    raise SemanticModelError(f"Ratio metric {name} cannot use nested ratio {dep}")
    return ModelRegistry(1, raw.get("catalog_schema", "marts"),
                         datasets, relationships, dimensions, metrics)


def validate_against_duckdb(registry: ModelRegistry, con) -> list[str]:
    """Return a list of errors found when comparing the YAML model with live views."""
    errors: list[str] = []
    for name, ds in registry.datasets.items():
        try:
            actual = {r[0] for r in con.execute(f"DESCRIBE {ds.table}").fetchall()}
        except Exception as exc:
            errors.append(f"{name}: cannot describe {ds.table}: {exc}")
            continue
        missing = set(ds.columns) - actual
        if missing:
            errors.append(f"{name}: missing columns in {ds.table}: {sorted(missing)}")
        dups = con.execute(
            f"SELECT COUNT(*) - COUNT(DISTINCT {ds.primary_key}) FROM {ds.table}"
        ).fetchone()[0]
        if dups:
            errors.append(f"{name}: primary key {ds.primary_key} has {dups} duplicates")
    return errors
