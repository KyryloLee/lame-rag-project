"""M5: question set validity, three eval modes, stage breakdown, CLI gates."""

from __future__ import annotations

import pytest

from rag.cli import main
from rag.config import ROOT
from rag.eval import (
    FixtureLLM,
    load_questions,
    run_e2e,
    run_retrieval,
    run_semantic,
)
from rag.prompts import REFUSAL
from rag.rag import RAGIndex
from rag.semantic.model import MODEL_PATH, load_model
from rag.semantic.query import SemanticQuery
from rag.store import VectorStore
from tests.test_rag import FakeEmbedder


@pytest.fixture
def questions():
    return load_questions()


@pytest.fixture
def offline_index(tmp_settings):
    idx = RAGIndex(tmp_settings,
                   store=VectorStore(tmp_settings.path(tmp_settings.rag_db_path)),
                   embedder=FakeEmbedder())
    idx.ingest_paths([ROOT / "data" / "sample_docs"])
    return idx


def test_question_set_shape_and_gold_queries(questions):
    assert len(questions) == 36
    routes = [q["route"] for q in questions]
    assert routes.count("dwh") == 12
    assert routes.count("rag") == 12
    assert routes.count("hybrid") == 8
    assert routes.count("refuse") == 4
    assert len({q["id"] for q in questions}) == 36
    registry = load_model(MODEL_PATH)
    refs = 0
    for q in questions:
        sq = q["expect"].get("semantic_query")
        if sq:
            SemanticQuery.from_dict(sq, registry)
        if "reference_sql" in q["expect"]:
            refs += 1
    assert refs == 6


def test_retrieval_mode_offline(tmp_settings, built_dwh, offline_index, questions, monkeypatch):
    monkeypatch.setattr("rag.eval.RAGIndex", lambda _s: offline_index)
    summary = run_retrieval(tmp_settings, questions, k=4)
    assert summary["total"] == 20  # rag + hybrid only
    # FakeEmbedder is a bag-of-words hash stub, so assert structural invariants
    # rather than the production BGE-small quality numbers.
    assert summary["checks"]["any_doc_hit_passed"] >= 10
    assert summary["checks"]["canary_in_context_passed"] >= 12
    assert len(summary["rows"]) == 20
    assert summary["stage_failures"] == {}


def test_semantic_mode_offline(tmp_settings, built_dwh, questions):
    summary = run_semantic(tmp_settings, questions)
    assert summary["total"] == 20  # dwh + hybrid only
    assert summary["passed"] == 20
    assert summary["checks"]["matches_reference_sql_passed"] == 6
    assert summary["checks"]["no_fact_to_fact_join_passed"] == 20
    assert summary["stage_failures"] == {}


def test_e2e_mode_offline(tmp_settings, built_dwh, offline_index, questions, monkeypatch):
    import rag.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "RAGIndex", lambda _s: offline_index)
    summary = run_e2e(tmp_settings, questions, offline=True, k=6)
    assert summary["total"] == 36
    assert summary["passed"] >= 30
    assert summary["checks"]["route_correct_passed"] == 36
    assert summary["checks"]["refusal_correct_passed"] == 4
    assert summary["stage_failures"] == {}
    assert summary["checks"]["dwh_executed_passed"] == 20
    assert summary["checks"]["rag_retrieved_passed"] == 20


def test_fixture_llm_refuses_without_evidence(questions):
    llm = FixtureLLM(questions)
    resp = llm.generate("USER QUESTION: random text\nANSWER:")
    assert resp.text == REFUSAL


def test_eval_cli_gates_and_reports(tmp_settings, built_dwh, offline_index,
                                    questions, monkeypatch, capsys):
    import rag.eval as eval_mod
    import rag.pipeline as pipeline_mod

    monkeypatch.setattr(eval_mod, "load_questions", lambda: questions)
    monkeypatch.setattr(eval_mod, "RAGIndex", lambda _s: offline_index)
    monkeypatch.setattr(pipeline_mod, "RAGIndex", lambda _s: offline_index)
    monkeypatch.setattr("rag.cli.load_settings", lambda: tmp_settings)

    assert main(["eval", "--mode", "e2e", "--limit", "2"]) == 2
    assert "Pass --yes" in capsys.readouterr().err

    assert main(["eval", "--mode", "retrieval", "--limit", "4"]) == 0
    assert "EVAL mode=retrieval" in capsys.readouterr().out

    assert main(["eval", "--mode", "semantic", "--limit", "2"]) == 0
    assert "EVAL mode=semantic" in capsys.readouterr().out

    assert main(["eval", "--mode", "e2e", "--offline", "--limit", "6"]) == 0
    assert "EVAL mode=e2e" in capsys.readouterr().out
