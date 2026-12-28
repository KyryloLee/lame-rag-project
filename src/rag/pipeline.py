"""Ordered two-source answer pipeline: semantic DWH first, then enriched RAG, then synthesis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag.config import Settings
from rag.llm import LLMClient, LLMError, build_llm_client
from rag.prompts import REFUSAL, answer_prompt, normalize_citations
from rag.rag import RAGIndex
from rag.router import Router, RouterError, enrich_rag_query
from rag.semantic.catalog_prompt import distinct_values
from rag.semantic.engine import SemanticLayer
from rag.semantic.model import MODEL_PATH, ModelRegistry, load_model
from rag.types import Answer, ChunkHit, QueryResult


@dataclass
class PipelineTrace:
    stages: dict[str, str] = field(default_factory=dict)
    route: str = ""
    reason: str = ""
    rag_query: str = ""
    semantic_query: dict[str, Any] | None = None
    dwh_result: QueryResult | None = None
    rag_hits: list[ChunkHit] = field(default_factory=list)
    llm_backend: str = ""
    tokens: dict[str, int] = field(default_factory=dict)
    repair_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stages": self.stages,
            "route": self.route,
            "reason": self.reason,
            "rag_query": self.rag_query,
            "semantic_query": self.semantic_query,
            "sql": self.dwh_result.sql if self.dwh_result else "",
            "tables": self.dwh_result.tables if self.dwh_result else [],
            "build_id": self.dwh_result.build_id if self.dwh_result else "",
            "rag_sources": [
                f"[Doc {i}] {h.source} (chunk #{h.chunk_index})"
                for i, h in enumerate(self.rag_hits, 1)
            ],
            "llm_backend": self.llm_backend,
            "tokens": self.tokens,
            "repair_count": self.repair_count,
        }


class Pipeline:
    def __init__(self, settings: Settings, *, llm: LLMClient | None = None,
                 registry: ModelRegistry | None = None,
                 semantic_layer: SemanticLayer | None = None,
                 rag_index: RAGIndex | None = None,
                 llm_backend: str | None = None,
                 llm_model: str | None = None):
        self.settings = settings
        self.registry = registry or load_model(MODEL_PATH)
        self.semantic_layer = semantic_layer or SemanticLayer(settings, self.registry)
        self._rag_index = rag_index
        self._llm = llm
        self._llm_backend = llm_backend
        self._llm_model = llm_model
        self.last_trace = PipelineTrace()

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = build_llm_client(self.settings, self._llm_backend, self._llm_model)
        return self._llm

    @property
    def rag_index(self) -> RAGIndex:
        if self._rag_index is None:
            self._rag_index = RAGIndex(self.settings)
        return self._rag_index

    def ask(self, question: str, *, source: str = "auto", k: int | None = None,
            max_answer_tokens: int = 800) -> Answer:
        trace = PipelineTrace()
        self.last_trace = trace
        router = Router(self.settings, self.llm, self.registry,
                        distinct_values(self.settings, self.registry))
        routed = router.plan(question, source, stages=trace.stages)
        trace.repair_count = routed.repair_count
        trace.route = routed.plan.route
        trace.reason = routed.plan.reason
        trace.semantic_query = routed.semantic_query
        trace.tokens.update(routed.tokens)
        trace.llm_backend = routed.llm_backend or self.llm.backend

        if routed.plan.route == "refuse":
            trace.stages["dwh_execute"] = "skipped"
            trace.stages["rag_retrieve"] = "skipped"
            trace.stages["answer"] = "refused_by_router"
            return Answer(REFUSAL, routed.plan.route, [], "", routed.semantic_query,
                          trace.tokens, trace.llm_backend)

        # --- Stage 1: deterministic semantic DWH (may raise RouterError on bad SQL) ---
        if routed.plan.route in ("dwh", "hybrid"):
            try:
                trace.dwh_result = self.semantic_layer.execute(routed.semantic_query)
                trace.stages["dwh_execute"] = "ok"
            except (RouterError, ValueError, RuntimeError) as exc:
                trace.stages["dwh_execute"] = f"failed: {exc}"
        else:
            trace.stages["dwh_execute"] = "skipped"

        # --- Stage 2: RAG retrieval, enriched with DWH values for hybrid ---
        if routed.plan.route in ("rag", "hybrid"):
            rag_query = (
                enrich_rag_query(question, routed.plan, trace.dwh_result)
                if routed.plan.route == "hybrid" else (routed.plan.rag_query or question)
            )
            trace.rag_query = rag_query
            try:
                trace.rag_hits = self.rag_index.retrieve(rag_query, k)
                trace.stages["rag_retrieve"] = "ok" if trace.rag_hits else "failed: empty index"
            except Exception as exc:
                trace.stages["rag_retrieve"] = f"failed: {exc}"
                trace.rag_hits = []
        else:
            trace.stages["rag_retrieve"] = "skipped"

        if trace.dwh_result is None and not trace.rag_hits:
            trace.stages["answer"] = "no_evidence"
            return Answer(REFUSAL, routed.plan.route, [], "", routed.semantic_query,
                          trace.tokens, trace.llm_backend)

        # --- Stage 3: grounded synthesis ---
        sources: list[str] = []
        if trace.dwh_result is not None:
            sources.append(
                f"[Data 1] {', '.join(trace.dwh_result.tables)} (build {trace.dwh_result.build_id})"
            )
        for i, hit in enumerate(trace.rag_hits, 1):
            sources.append(f"[Doc {i}] {hit.source} (chunk #{hit.chunk_index})")

        prompt = answer_prompt(question, semantic_query=routed.semantic_query,
                               dwh_result=trace.dwh_result, rag_hits=trace.rag_hits)
        try:
            resp = self.llm.generate(prompt, max_tokens=max_answer_tokens, temperature=0.1)
        except LLMError as exc:
            trace.stages["answer"] = f"failed: {exc}"
            raise
        trace.stages["answer"] = "ok"
        trace.llm_backend = resp.backend
        for key, val in resp.tokens.items():
            trace.tokens[key] = trace.tokens.get(key, 0) + val

        return Answer(
            text=normalize_citations(resp.text),
            route=routed.plan.route,
            sources=sources,
            sql=trace.dwh_result.sql if trace.dwh_result else "",
            semantic_query=routed.semantic_query,
            tokens=trace.tokens,
            llm_backend=resp.backend,
        )
