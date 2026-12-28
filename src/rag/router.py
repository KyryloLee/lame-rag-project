"""LLM-based routing + semantic query planning with one repair retry."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from rag.config import Settings
from rag.llm import LLMClient, LLMError
from rag.prompts import parse_json_object, router_prompt
from rag.semantic.catalog_prompt import distinct_values
from rag.semantic.model import ModelRegistry
from rag.semantic.query import SemanticQuery, SemanticValidationError
from rag.types import QueryResult, RoutePlan

ENRICH_DIMS = ("product_id", "policy_code", "bulletin_code", "failure_code", "batch_code")
MAX_RAG_QUERY_CHARS = 160


class RouterError(RuntimeError):
    pass


@dataclass
class RouterResult:
    plan: RoutePlan
    semantic_query: dict[str, Any] | None
    llm_backend: str = ""
    tokens: dict[str, int] = field(default_factory=dict)
    stages: dict[str, str] = field(default_factory=dict)
    repair_count: int = 0


class Router:
    def __init__(self, settings: Settings, llm: LLMClient, registry: ModelRegistry,
                 allowed_values: dict[str, list[str]] | None = None):
        self.settings = settings
        self.llm = llm
        self.registry = registry
        self.allowed_values = allowed_values if allowed_values is not None else distinct_values(settings, registry)

    def plan(self, question: str, source: str = "auto",
             stages: dict[str, str] | None = None) -> RouterResult:
        stages = stages if stages is not None else {}
        stages.update({"route": "pending", "semantic_query": "skipped"})
        total_tokens: dict[str, int] = {}
        repair_count = 0
        repair_error: str | None = None
        last_backend = ""

        for attempt in range(2):
            prompt = router_prompt(question, self.registry, self.allowed_values,
                                   source=source, repair_error=repair_error)
            try:
                resp = self.llm.generate(prompt, max_tokens=1000, temperature=0.1)
            except LLMError as exc:
                stages["route"] = f"failed: {exc}"
                raise RouterError(f"Routing failed: {exc}") from exc
            last_backend = resp.backend
            for k, v in resp.tokens.items():
                total_tokens[k] = total_tokens.get(k, 0) + v

            try:
                obj = parse_json_object(resp.text)
                route = str(obj.get("route", "")).strip().lower()
                if source != "auto" and route != source:
                    raise SemanticValidationError(f"route must be '{source}' (got '{route}')")
                if route not in ("dwh", "rag", "hybrid", "refuse"):
                    raise SemanticValidationError(f"Invalid route '{route}'")
                sq = obj.get("semantic_query")
                if route in ("dwh", "hybrid"):
                    # Some models emit the nested object as a JSON-encoded string.
                    if isinstance(sq, str):
                        try:
                            sq = json.loads(sq)
                        except ValueError as exc:
                            raise SemanticValidationError(
                                f"semantic_query string is not valid JSON: {exc}"
                            ) from exc
                    if not isinstance(sq, dict):
                        raise SemanticValidationError(
                            "semantic_query is required as a JSON object for dwh/hybrid routes"
                        )
                    SemanticQuery.from_dict(sq, self.registry)  # strict validation
                else:
                    sq = None
                plan = RoutePlan(
                    route=route,
                    reason=str(obj.get("reason", ""))[:300],
                    dwh_question=str(obj.get("dwh_question", ""))[:300],
                    rag_query=str(obj.get("rag_query", ""))[:300],
                )
                stages["route"] = "ok"
                stages["semantic_query"] = "ok" if sq else "not_needed"
                return RouterResult(plan, sq, last_backend, total_tokens, stages, repair_count)
            except (ValueError, SemanticValidationError, TypeError) as exc:
                stages["route"] = "invalid_json_or_route"
                stages["semantic_query"] = "failed" if source in ("dwh", "hybrid", "auto") else "not_needed"
                if attempt == 0:
                    repair_count = 1
                    tail = resp.text[-400:].strip()
                    repair_error = f"{exc}\nREJECTED OUTPUT (tail): {tail}" if tail else str(exc)
                    continue
                stages["semantic_query"] = f"failed: {exc}"
                raise RouterError(
                    f"Semantic query validation failed after 1 repair: {exc}"
                ) from exc

        raise RouterError("Unreachable router state")


def enrich_rag_query(question: str, plan: RoutePlan, dwh_result: QueryResult | None) -> str:
    """Append up to 4 distinct short DWH values to the RAG query (<=160 chars)."""
    base = (plan.rag_query if plan.rag_query else question).strip()
    if dwh_result is None or not dwh_result.rows:
        return base[:MAX_RAG_QUERY_CHARS]

    col_idx = {c.lower(): i for i, c in enumerate(dwh_result.columns)}
    values: list[str] = []
    base_lower = base.lower()
    for dim in ENRICH_DIMS:
        if dim not in col_idx or len(values) >= 4:
            continue
        i = col_idx[dim]
        distinct: list[str] = []
        for row in dwh_result.rows[:15]:
            v = row[i]
            if v is None or isinstance(v, (int, float)):
                continue
            s = str(v).strip()
            if 1 <= len(s) <= 40 and s not in distinct:
                distinct.append(s)
        # Values already mentioned in the question are the strongest disambiguation signal.
        ordered = [s for s in distinct if s.lower() in base_lower] + [
            s for s in distinct if s.lower() not in base_lower
        ]
        for s in ordered:
            if len(values) >= 4:
                break
            values.append(s)
    if not values:
        return base[:MAX_RAG_QUERY_CHARS]
    extra = " ".join(values)
    combined = f"{base} [{extra}]"
    if len(combined) > MAX_RAG_QUERY_CHARS:
        combined = base[:MAX_RAG_QUERY_CHARS - len(extra) - 3].rstrip() + f" [{extra}]"
    return combined[:MAX_RAG_QUERY_CHARS]
