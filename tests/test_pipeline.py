"""M4: routing, 1-repair retry, ordered hybrid execution, citations, CLI gates."""

from __future__ import annotations

import json

import pytest

import rag.cli as cli_mod
import rag.llm as llm_mod
import rag.pipeline as pipeline_mod
from rag.cli import build_parser, main
from rag.config import ROOT, Settings
from rag.pipeline import Pipeline
from rag.prompts import REFUSAL
from rag.rag import RAGIndex
from rag.router import RouterError, enrich_rag_query
from rag.semantic.model import MODEL_PATH, load_model
from rag.store import VectorStore
from tests.fakes import FakeLLM
from tests.test_rag import FakeEmbedder


@pytest.fixture
def fake_index(tmp_settings):
    idx = RAGIndex(tmp_settings, store=VectorStore(tmp_settings.path(tmp_settings.rag_db_path)),
                   embedder=FakeEmbedder())
    idx.ingest_text(
        "Recall bulletin EB-07 covers XR-4 batch B2025-14 OVERHEAT failures. "
        "Warranty extension from 14 to 20 months and 7.4 N·m heatsink torque.",
        "data/sample_docs/recall_bulletin_eb_07.txt", file_type="txt",
    )
    return idx


@pytest.fixture
def pipe(tmp_settings, built_dwh, fake_index):
    registry = load_model(MODEL_PATH)
    llm = FakeLLM()
    p = Pipeline(tmp_settings, llm=llm, registry=registry, rag_index=fake_index)
    return p, llm


def test_dwh_route_executes_semantic_layer_only(pipe):
    p, llm = pipe
    llm.route = "dwh"
    answer = p.ask("What is total revenue?", source="dwh")
    assert answer.route == "dwh"
    assert "[Data 1]" in answer.text
    assert answer.sql.startswith("WITH ")
    assert answer.sources[0].startswith("[Data 1] marts.fact_orders")
    assert p.last_trace.stages["dwh_execute"] == "ok"
    assert p.last_trace.stages["rag_retrieve"] == "skipped"
    assert p.last_trace.stages["answer"] == "ok"
    assert answer.tokens["total"] == 360  # router + synthesis


def test_rag_route_retrieves_only(pipe):
    p, llm = pipe
    llm.route = "rag"
    answer = p.ask("What does recall bulletin EB-07 require?", source="rag")
    assert answer.route == "rag"
    assert "[Doc 1]" in answer.text
    assert answer.sources[0].startswith("[Doc 1] data/sample_docs/")
    assert p.last_trace.stages["dwh_execute"] == "skipped"
    assert p.last_trace.stages["rag_retrieve"] == "ok"
    assert answer.sql == ""


def test_hybrid_runs_dwh_first_then_enriches_rag(pipe):
    p, llm = pipe
    llm.route = "hybrid"
    llm.semantic_query = {
        "metrics": ["claim_count"], "dimensions": ["product_id"], "limit": 5
    }
    answer = p.ask("How many claims for XR-4 and what does EB-07 say?", source="hybrid")
    assert p.last_trace.stages["dwh_execute"] == "ok"
    assert p.last_trace.stages["rag_retrieve"] == "ok"
    assert "[Data 1]" in answer.text and "[Doc 1]" in answer.text
    assert "XR-4" in p.last_trace.rag_query
    assert len(p.last_trace.rag_query) <= 160
    assert list(p.last_trace.stages)[:3] == ["route", "semantic_query", "dwh_execute"]


def test_enrich_rag_query_caps_values_and_length():
    from rag.types import QueryResult, RoutePlan

    result = QueryResult(
        columns=["product_id", "policy_code", "bulletin_code", "failure_code", "batch_code"],
        rows=[("XR-4", "WP-HOME-2025", "EB-07", "OVERHEAT", "B2025-14")],
        sql="SELECT 1",
    )
    plan = RoutePlan("hybrid", rag_query="What does the policy say about this failure?")
    q = enrich_rag_query("orig", plan, result)
    assert q.count("[") == 1 and len(q) <= 160
    assert "XR-4" in q and "WP-HOME-2025" in q and "EB-07" in q and "OVERHEAT" in q
    assert "B2025-14" not in q  # max 4 distinct values
    assert enrich_rag_query("orig", plan, None) == plan.rag_query


def test_router_repairs_invalid_semantic_query_once(pipe):
    p, llm = pipe
    llm.repair_first = True
    llm.route = "dwh"
    llm.semantic_query = {"metrics": ["revenue"], "limit": 5}
    answer = p.ask("Total revenue?", source="dwh")
    assert "[Data 1]" in answer.text
    assert p.last_trace.repair_count == 1
    assert len(llm.calls) == 3  # 2 router + 1 synthesis
    assert "VALIDATION ERROR" in llm.calls[1]


def test_router_accepts_json_encoded_semantic_query(pipe):
    p, llm = pipe
    original = FakeLLM.generate

    def stringified(prompt, **kwargs):
        resp = original(llm, prompt, **kwargs)
        if "SEMANTIC CATALOG" in prompt:
            obj = json.loads(resp.text)
            if isinstance(obj.get("semantic_query"), dict):
                obj["semantic_query"] = json.dumps(obj["semantic_query"])
                return llm_mod.LLMResponse(
                    text=json.dumps(obj), backend="fake", model=llm.model,
                    tokens=llm.tokens,
                )
        return resp

    llm.generate = stringified
    llm.route = "dwh"
    answer = p.ask("Total revenue?", source="dwh")
    assert "[Data 1]" in answer.text
    assert p.last_trace.repair_count == 0
    assert isinstance(answer.semantic_query, dict)


def test_router_repair_prompt_includes_rejected_output_tail(pipe):
    p, llm = pipe
    original = FakeLLM.generate

    def broken_then_ok(prompt, **kwargs):
        if "SEMANTIC CATALOG" in prompt and "VALIDATION ERROR" not in prompt:
            return llm_mod.LLMResponse(
                text='{"route":"dwh","reason":"truncated mid',
                backend="fake", model=llm.model, tokens=llm.tokens,
            )
        return original(llm, prompt, **kwargs)

    llm.generate = broken_then_ok
    llm.route = "dwh"
    answer = p.ask("Total revenue?", source="dwh")
    assert "[Data 1]" in answer.text
    assert p.last_trace.repair_count == 1
    assert len(llm.calls) == 2  # repair router + synthesis
    assert "REJECTED OUTPUT" in llm.calls[0]
    assert "truncated mid" in llm.calls[0]


def test_router_fails_after_one_repair(pipe):
    p, llm = pipe
    llm.repair_first = False
    llm.semantic_query = {"metrics": ["not_a_metric"]}
    with pytest.raises(RouterError, match="after 1 repair"):
        p.ask("Total revenue?", source="dwh")
    assert p.last_trace.stages["semantic_query"].startswith("failed:")


def test_answer_citations_normalized_to_ascii(pipe):
    from rag.prompts import normalize_citations

    assert normalize_citations("value【Data 1】 and 【Doc 2】 [Doc 3]") == (
        "value[Data 1] and [Doc 2] [Doc 3]"
    )
    p, llm = pipe
    llm.route = "dwh"
    llm.answer_text = "Total is 42【Data 1】"
    answer = p.ask("Total revenue?", source="dwh")
    assert answer.text == "Total is 42[Data 1]"


def test_refusal_when_no_evidence(tmp_settings, built_dwh):
    empty = RAGIndex(tmp_settings,
                     store=VectorStore(tmp_settings.path(tmp_settings.rag_db_path)),
                     embedder=FakeEmbedder())
    llm = FakeLLM(route="rag")
    p = Pipeline(tmp_settings, llm=llm, rag_index=empty)
    answer = p.ask("What does EB-07 say?")
    assert answer.text == REFUSAL
    assert p.last_trace.stages["answer"] == "no_evidence"
    assert len(llm.calls) == 1


def test_refuse_route(tmp_settings, built_dwh):
    llm = FakeLLM(route="refuse")
    p = Pipeline(tmp_settings, llm=llm)
    answer = p.ask("Who won the World Cup in 1998?")
    assert answer.text == REFUSAL
    assert p.last_trace.stages["dwh_execute"] == "skipped"
    assert p.last_trace.stages["rag_retrieve"] == "skipped"
    assert len(llm.calls) == 1


def test_ask_models_and_doctor_ping_cli(tmp_settings, built_dwh, fake_index,
                                        monkeypatch, capsys):
    llm = FakeLLM(route="dwh", semantic_query={"metrics": ["revenue"], "limit": 3})
    monkeypatch.setattr(pipeline_mod, "build_llm_client", lambda _s, *a: llm)
    monkeypatch.setattr(pipeline_mod, "RAGIndex", lambda _s: fake_index)
    monkeypatch.setattr(llm_mod, "build_llm_client", lambda _s: llm)
    monkeypatch.setattr(cli_mod, "load_settings", lambda: tmp_settings)

    assert main(["ask", "Total revenue?", "--source", "dwh", "--json", "--show-sql"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["route"] == "dwh"
    assert payload["sql"].startswith("WITH ")
    assert payload["trace"]["stages"]["answer"] == "ok"

    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert "groq" in out and "opencode" in out

    assert main(["doctor", "--ping-llm"]) == 0
    assert "ping LLM:          OK" in capsys.readouterr().out


def test_doctor_ping_uses_sufficient_token_budget(tmp_settings, monkeypatch):
    from rag.llm import LLMResponse
    seen: dict = {}

    class PingLLM:
        backend = "groq"
        model = "openai/gpt-oss-20b"

        def generate(self, prompt, *, max_tokens=800, temperature=0.1):
            seen["max_tokens"] = max_tokens
            return LLMResponse("OK", backend=self.backend, model=self.model)

    monkeypatch.setattr(cli_mod, "load_settings", lambda: tmp_settings)
    monkeypatch.setattr(llm_mod, "build_llm_client", lambda _s: PingLLM())
    assert main(["doctor", "--ping-llm"]) == 0
    assert seen["max_tokens"] >= 128
