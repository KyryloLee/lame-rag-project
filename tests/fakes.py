"""Offline fakes shared by pipeline and evaluation tests."""

from __future__ import annotations

import json
from typing import Any, Callable

from rag.llm import LLMResponse
from rag.prompts import REFUSAL


class FakeLLM:
    """Deterministic two-stage fake LLM (no network, no subprocess)."""

    backend = "fake"

    def __init__(self, *, semantic_query: dict[str, Any] | None = None,
                 route: str | None = None,
                 route_fn: Callable[[str], str] | None = None,
                 repair_first: bool = False,
                 answer_text: str | None = None,
                 model: str = "fake-llm"):
        self.model = model
        self.semantic_query = semantic_query or {
            "metrics": ["revenue", "claim_count"], "limit": 10
        }
        self.route = route
        self.route_fn = route_fn
        self.repair_first = repair_first
        self.answer_text = answer_text
        self.calls: list[str] = []
        self.tokens = {"input": 120, "output": 60, "total": 180}

    def _question(self, prompt: str) -> str:
        marker = "USER QUESTION: "
        return prompt.rsplit(marker, 1)[-1].splitlines()[0] if marker in prompt else ""

    def _decide_route(self, question: str) -> str:
        if self.route_fn:
            return self.route_fn(question)
        if self.route:
            return self.route
        q = question.lower()
        has_number = any(w in q for w in (
            "revenue", "how many", "count", "rate", "total", "average", "avg",
            "highest", "most", "sales", "claims", "units", "margin", "orders",
        ))
        has_narrative = any(w in q for w in (
            "policy", "bulletin", "eb-07", "why", "explain", "torque", "guide",
            "coverage", "terms", "procedure", "document", "sla", "warranty extension",
        ))
        if has_number and has_narrative:
            return "hybrid"
        if has_number:
            return "dwh"
        if has_narrative:
            return "rag"
        return "refuse"

    def generate(self, prompt: str, *, max_tokens: int = 800,
                 temperature: float = 0.1) -> LLMResponse:
        self.calls.append(prompt)
        if "SEMANTIC CATALOG" in prompt:
            if self.repair_first and len(self.calls) == 1:
                return LLMResponse(
                    text=json.dumps({"route": "dwh", "reason": "first try",
                                     "semantic_query": {"metrics": ["bogus_metric"]}}),
                    backend=self.backend, model=self.model, tokens=self.tokens,
                )
            question = self._question(prompt)
            route = self._decide_route(question)
            obj: dict[str, Any] = {
                "route": route,
                "reason": f"fake route {route}",
                "dwh_question": question,
                "rag_query": question,
                "semantic_query": self.semantic_query if route in ("dwh", "hybrid") else None,
            }
            return LLMResponse(text=json.dumps(obj), backend=self.backend,
                               model=self.model, tokens=self.tokens)

        if self.answer_text is not None:
            return LLMResponse(text=self.answer_text, backend=self.backend,
                               model=self.model, tokens=self.tokens)
        if "[Data 1]" not in prompt and "[Doc " not in prompt:
            return LLMResponse(text=REFUSAL, backend=self.backend,
                               model=self.model, tokens=self.tokens)
        parts = []
        if "[Data 1]" in prompt:
            parts.append("[Data 1] Structured result included.")
        if "[Doc " in prompt:
            parts.append("[Doc 1] Document context included.")
        return LLMResponse(text=" ".join(parts), backend=self.backend,
                           model=self.model, tokens=self.tokens)
