"""Offline and live evaluation over eval/questions.jsonl."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag.config import ROOT, Settings
from rag.llm import LLMError, LLMResponse
from rag.pipeline import Pipeline
from rag.prompts import REFUSAL
from rag.rag import RAGIndex
from rag.router import RouterError
from rag.semantic.compiler import compile_query
from rag.semantic.engine import SemanticLayer
from rag.semantic.model import MODEL_PATH, load_model
from rag.semantic.query import SemanticQuery

QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"


class EvalError(RuntimeError):
    pass


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    if not path.is_file():
        raise EvalError(f"Question set not found: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        for key in ("id", "route", "question", "expect"):
            if key not in r:
                raise EvalError(f"Question {r.get('id', '?')} missing '{key}'")
    return rows


def _empty_summary(mode: str) -> dict[str, Any]:
    return {
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total": 0,
        "passed": 0,
        "by_route": {},
        "checks": {},
        "stages": {},
        "stage_failures": {},
        "rows": [],
    }


def _finalize(summary: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary["rows"] = rows
    summary["total"] = len(rows)
    summary["passed"] = sum(1 for r in rows if r["passed"])
    by_route: dict[str, Counter] = {}
    checks: Counter = Counter()
    stages: Counter = Counter()
    fails: Counter = Counter()
    for r in rows:
        b = by_route.setdefault(r["route"], Counter())
        b["total"] += 1
        b["passed"] += int(r["passed"])
        for name, ok in r.get("checks", {}).items():
            checks[name + ("_passed" if ok else "_failed")] += 1
        for stage, status in r.get("stages", {}).items():
            stages[status.split(":")[0].strip()] += 1
            if status.startswith("failed"):
                fails[stage] += 1
        if r.get("error"):
            fails["exception"] += 1
    summary["by_route"] = {
        k: {"total": v["total"], "passed": v["passed"],
            "accuracy": round(v["passed"] / v["total"], 4) if v["total"] else 0.0}
        for k, v in sorted(by_route.items())
    }
    summary["checks"] = dict(sorted(checks.items()))
    summary["stages"] = dict(sorted(stages.items()))
    summary["stage_failures"] = dict(sorted(fails.items()))
    return summary


def _rows_close(actual, expected, tol: float = 1e-6) -> bool:
    if len(actual) != len(expected):
        return False
    key = lambda r: tuple("" if v is None else str(v) for v in r)
    for ra, rb in zip(sorted(actual, key=key), sorted(expected, key=key)):
        for va, vb in zip(ra, rb):
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                if abs(va - vb) > tol:
                    return False
            elif va != vb:
                return False
    return True


def run_retrieval(settings: Settings, questions: list[dict], *,
                  k: int | None = None) -> dict[str, Any]:
    """Recall@k / canary-in-context over RAG and hybrid questions (0 LLM calls)."""
    summary = _empty_summary("retrieval")
    index = RAGIndex(settings)
    top = settings.rag_top_k if k is None else k
    rows: list[dict] = []
    for q in questions:
        expect = q["expect"]
        if "doc_hits" not in expect:
            continue
        hits = index.retrieve(q["question"], top)
        sources = [Path(h.source).name for h in hits]
        needed = expect["doc_hits"]
        found = [d for d in needed if d in sources]
        canaries = expect.get("must_contain", [])
        context = "\n".join(h.text for h in hits)
        canary_hits = [c for c in canaries if c in context]
        checks = {
            "doc_recall": len(found) == len(needed),
            "any_doc_hit": bool(found),
            "canary_in_context": all(c in context for c in canaries) if canaries else True,
        }
        rows.append({
            "id": q["id"], "route": q["route"], "question": q["question"],
            "passed": checks["any_doc_hit"] and checks["canary_in_context"],
            "checks": checks,
            "metrics": {
                "recall_at_k": round(len(found) / len(needed), 4),
                "hit_rank": sources.index(found[0]) + 1 if found else None,
                "canary_found": len(canary_hits),
                "canary_total": len(canaries),
            },
            "top_sources": sources[:top],
            "stages": {"retrieve": "ok" if hits else "failed: empty index"},
        })
    summary["k"] = top
    return _finalize(summary, rows)


def run_semantic(settings: Settings, questions: list[dict]) -> dict[str, Any]:
    """Execute gold semantic queries and verify golden rows + SQL safety (0 LLM calls)."""
    summary = _empty_summary("semantic")
    registry = load_model(MODEL_PATH)
    layer = SemanticLayer(settings, registry)
    rows: list[dict] = []
    for q in questions:
        expect = q["expect"]
        if "semantic_query" not in expect:
            continue
        checks: dict[str, bool] = {}
        try:
            parsed = SemanticQuery.from_dict(expect["semantic_query"], registry)
            result = layer.execute(parsed)
            compiled = compile_query(parsed, registry)
            sql = compiled.sql
            join_targets = set(re.findall(r"\bJOIN\s+(marts\.\w+)", sql))
            checks["query_valid"] = True
            checks["executes"] = True
            # Each fact is aggregated in its own CTE; no fact may appear as a JOIN target.
            checks["no_fact_to_fact_join"] = not any(
                t.startswith("marts.fact_") for t in join_targets
            )
            checks["read_only_sql"] = ";" not in sql and "--" not in sql and "/*" not in sql
            checks["params_bound"] = sql.count("?") == len(compiled.params)
            checks["has_rows"] = result.row_count > 0
            if "reference_sql" in expect:
                from rag.dwh.connection import connect_read
                c = connect_read(settings.path(settings.dwh_catalog_db),
                                 settings.duckdb_memory_limit)
                try:
                    cur = c.execute(expect["reference_sql"])
                    ref_cols = [d[0] for d in cur.description]
                    ref_rows = cur.fetchall()
                finally:
                    c.close()
                checks["matches_reference_sql"] = (
                    list(result.columns) == ref_cols
                    and _rows_close(result.rows, ref_rows)
                )
            rows.append({
                "id": q["id"], "route": q["route"], "question": q["question"],
                "passed": all(checks.values()),
                "checks": checks,
                "metrics": {"rows": result.row_count, "elapsed_ms": result.elapsed_ms},
                "sql": result.sql,
                "stages": {"compile": "ok", "execute": "ok"},
            })
        except Exception as exc:
            rows.append({
                "id": q["id"], "route": q["route"], "question": q["question"],
                "passed": False, "checks": checks,
                "error": f"{type(exc).__name__}: {exc}",
                "stages": {"compile": "failed" if not checks.get("query_valid") else "ok",
                           "execute": "failed"},
            })
    return _finalize(summary, rows)


_AGGREGATION_PHRASES = (
    "total ", "average", " avg ", "rate", "trend", "break down",
    "claim count", "claims were filed", "how many claims", "how many orders",
    "how many completed", "how much revenue", "revenue came", "revenue occurred",
    "qualify as eligible", "compare", "most revenue", "units sold",
    "revenue by", "claims by", "rate by", "cost by", "margin by", "units by",
    "count by", "counts by", "value by", "by customer region", "by product",
    "by region", "by segment", "by channel", "by failure code",
    "by warranty policy code", "by manufacturing batch code",
)
_NARRATIVE_WORDS = (
    "policy", "bulletin", "eb-07", "why", "explain", "torque", "guide", "coverage",
    "terms", "procedure", "document", "sla", "deadline", "remedy", "diagnostics",
    "response", "definition", "statuses", "promise", "driven", "lot ", "specification",
    "spike", "program", "what explains", "world cup", "capital of", "quicksort", "weather",
)


def _heuristic_route(question: str) -> str:
    """Simple deterministic router stub used only by --offline e2e baseline."""
    q = question.lower()
    if any(w in q for w in ("world cup", "capital of", "quicksort", "weather forecast")):
        return "refuse"
    has_agg = any(w in q for w in _AGGREGATION_PHRASES)
    has_doc = any(w in q.replace("policy code", "dimension_code") for w in _NARRATIVE_WORDS)
    if has_agg and has_doc:
        return "hybrid"
    if has_agg:
        return "dwh"
    return "rag"


class FixtureLLM:
    """Offline two-stage LLM stub: heuristic routing + grounded context formatting."""

    backend = "fake"
    model = "fixture-llm"

    def __init__(self, questions: list[dict]):
        self.questions = questions
        self.calls: list[str] = []

    def _current_question(self, prompt: str) -> dict | None:
        if "USER QUESTION: " not in prompt:
            return None
        text = prompt.rsplit("USER QUESTION: ", 1)[-1].splitlines()[0].strip()
        return next((q for q in self.questions if q["question"] == text), None)

    def generate(self, prompt: str, *, max_tokens: int = 800,
                 temperature: float = 0.1) -> LLMResponse:
        self.calls.append(prompt)
        tokens = {"input": 100, "output": 40, "total": 140}
        if "SEMANTIC CATALOG" in prompt:
            q = self._current_question(prompt)
            route = _heuristic_route(q["question"]) if q else "refuse"
            sq = q["expect"].get("semantic_query") if q else None
            return LLMResponse(
                text=json.dumps({
                    "route": route, "reason": "offline heuristic",
                    "dwh_question": q["question"] if q else "",
                    "rag_query": q["question"] if q else "",
                    "semantic_query": sq if route in ("dwh", "hybrid") else None,
                }),
                backend=self.backend, model=self.model, tokens=tokens,
            )

        q = self._current_question(prompt)
        if q is None:
            return LLMResponse(text=REFUSAL, backend=self.backend,
                               model=self.model, tokens=tokens)
        expect = q["expect"]
        if "[Data 1]" not in prompt and "[Doc " not in prompt:
            return LLMResponse(text=REFUSAL, backend=self.backend,
                               model=self.model, tokens=tokens)
        parts: list[str] = []
        if "[Data 1]" in prompt:
            parts.append("[Data 1] Structured DWH rows retrieved.")
        if "[Doc " in prompt:
            parts.append("[Doc 1] Relevant document context retrieved.")
        for token in expect.get("must_contain", []):
            if token in prompt:
                parts.append(token)
        return LLMResponse(text=" ".join(parts), backend=self.backend,
                           model=self.model, tokens=tokens)


def run_e2e(settings: Settings, questions: list[dict], *,
            llm_preferred: str | None = None, offline: bool = False,
            delay: float = 0.0, k: int | None = None) -> dict[str, Any]:
    """Run the full ask pipeline and score routes, stages, evidence, citations, canaries."""
    summary = _empty_summary("e2e")
    summary["offline"] = offline
    fake = FixtureLLM(questions) if offline else None
    pipeline = Pipeline(settings, llm=fake, llm_backend=llm_preferred) if (
        offline or llm_preferred
    ) else Pipeline(settings)
    rows: list[dict] = []
    for i, q in enumerate(questions):
        expect = q["expect"]
        checks: dict[str, bool] = {}
        error = None
        try:
            answer = pipeline.ask(q["question"], source="auto", k=k)
            trace = pipeline.last_trace
            checks["route_correct"] = answer.route == q["route"]
            if q["route"] == "refuse":
                checks["refusal_correct"] = answer.text == REFUSAL
            else:
                checks["not_refused"] = answer.text != REFUSAL
                if q["route"] in ("dwh", "hybrid"):
                    checks["dwh_executed"] = trace.dwh_result is not None
                    if answer.sql:
                        checks["sql_read_only"] = (
                            ";" not in trace.dwh_result.sql
                            and trace.dwh_result.sql.count("?") == 0
                        )
                if q["route"] in ("rag", "hybrid"):
                    checks["rag_retrieved"] = bool(trace.rag_hits)
                canaries = expect.get("must_contain", [])
                if canaries:
                    checks["canaries_present"] = all(
                        c.lower() in answer.text.lower() for c in canaries
                    )
                if trace.dwh_result is not None or trace.rag_hits:
                    checks["cited"] = "[Data 1]" in answer.text or "[Doc " in answer.text
            row = {
                "id": q["id"], "route": q["route"], "question": q["question"],
                "predicted_route": answer.route,
                "answer": answer.text,
                "sources": answer.sources,
                "semantic_query": answer.semantic_query,
                "tokens": answer.tokens,
                "llm_backend": answer.llm_backend,
                "checks": checks,
                "passed": all(checks.values()) and not any(
                    s.startswith("failed") for s in trace.stages.values()
                ),
                "stages": dict(trace.stages),
                "repair_count": trace.repair_count,
            }
        except (RouterError, LLMError, ValueError, RuntimeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            stages = dict(pipeline.last_trace.stages)
            row = {
                "id": q["id"], "route": q["route"], "question": q["question"],
                "passed": False, "checks": checks, "stages": stages, "error": error,
            }
        if error:
            row["error"] = error
        rows.append(row)
        if delay > 0 and i + 1 < len(questions):
            time.sleep(delay)
    return _finalize(summary, rows)


def format_report(summary: dict[str, Any]) -> str:
    lines = [
        f"EVAL mode={summary['mode']}  total={summary['total']}  "
        f"passed={summary['passed']} ({summary['passed'] / max(summary['total'], 1):.1%})",
        "",
        "By route:",
    ]
    for route, info in summary["by_route"].items():
        lines.append(f"  {route:<8} {info['passed']:>2}/{info['total']:<2}  ({info['accuracy']:.1%})")
    lines.append("\nChecks:")
    for k, v in summary["checks"].items():
        lines.append(f"  {k:<28} {v}")
    if summary["stage_failures"]:
        lines.append("\nStage failures:")
        for k, v in summary["stage_failures"].items():
            lines.append(f"  {k:<28} {v}")
    failed = [r for r in summary["rows"] if not r["passed"]]
    if failed:
        lines.append("\nFailed rows:")
        for r in failed[:15]:
            bad = [k for k, ok in r["checks"].items() if not ok]
            lines.append(f"  {r['id']} [{r['route']}] {bad} {r.get('error', '')[:120]}")
    return "\n".join(lines)


def save_report(summary: dict[str, Any], out: Path | None = None) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = out or (RESULTS_DIR / f"{summary['mode']}-{int(time.time())}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return path
