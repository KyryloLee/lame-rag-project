"""Prompt builders and strict JSON extraction for the two LLM stages."""

from __future__ import annotations

import json
import re
from typing import Any

from rag.semantic.catalog_prompt import catalog_spec
from rag.semantic.model import ModelRegistry

REFUSAL = "I don't have enough information in the available data and documents to answer that."

_ROUTER_HEADER = """You are a query planner for the Northstar Robotics assistant.
Decide which source(s) can answer the user's question and output ONE JSON object.

Routes:
- "dwh": question needs numbers, totals, rates, counts, trends, rankings, or comparisons over
  orders and warranty claims.
- "rag": question asks about warranty policy text, recall bulletins, engineering causes,
  installation steps, service levels, or other narrative documents.
- "hybrid": question needs BOTH structured numbers and narrative policy/engineering context
  (for example an effect on claims plus the recall terms that explain it).
- "refuse": the question is out of scope for the Northstar DWH and documents.

If the route is "dwh" or "hybrid", include "semantic_query" following the catalog below.
If the route is "rag" or "refuse", set "semantic_query" to null.
Output ONLY valid JSON with keys: route, reason, dwh_question, rag_query, semantic_query.
No markdown, no commentary.

"""


def router_prompt(question: str, registry: ModelRegistry,
                  allowed_values: dict[str, list[str]], *, source: str = "auto",
                  repair_error: str | None = None) -> str:
    parts = [_ROUTER_HEADER]
    if source != "auto":
        parts.append(f"SOURCE OVERRIDE: the route MUST be '{source}'.\n")
    parts.append(catalog_spec(registry, allowed_values))
    parts.append(f"\nUSER QUESTION: {question}\n")
    if repair_error:
        parts.append(
            "Your previous JSON was rejected. Fix ONLY the error below and output valid JSON.\n"
            f"VALIDATION ERROR: {repair_error}\n"
        )
    return "\n".join(parts)


def _format_csv_preview(result) -> str:
    import csv
    import io

    max_rows = 15
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(result.columns)
    for row in result.rows[:max_rows]:
        w.writerow(["" if v is None else str(v) for v in row])
    text = buf.getvalue().rstrip()
    if result.row_count > max_rows:
        text += f"\n... ({result.row_count} rows total; showing first {max_rows})"
    return text


def answer_prompt(question: str, *, semantic_query: dict[str, Any] | None = None,
                  dwh_result=None, rag_hits: list | None = None,
                  max_context_chars: int = 4500) -> str:
    """Build grounded synthesis prompt with capped CSV and RAG context."""
    rag_hits = rag_hits or []
    blocks = [
        "You answer questions about the fictional Northstar Robotics business using ONLY "
        "the evidence below. Never invent numbers or policy terms.",
        "If the evidence is insufficient, reply with EXACTLY this sentence and nothing else:",
        f'"{REFUSAL}"',
        "",
        "Citations: use [Data 1] for the DWH result table and [Doc N] for document chunks, "
        "with plain ASCII square brackets (never full-width 【】 brackets). "
        "Use the exact [Doc N] numbers from the context. Keep the answer concise (2-5 sentences) "
        "and include the numbers and codes verbatim from the data.",
    ]

    if dwh_result is not None:
        blocks += [
            "",
            f"[Data 1] Semantic DWH result (build {dwh_result.build_id}, "
            f"tables: {', '.join(dwh_result.tables)}, {dwh_result.row_count} rows):",
            "```csv",
            _format_csv_preview(dwh_result),
            "```",
        ]
        if semantic_query:
            blocks.append(f"Executed semantic query: {json.dumps(semantic_query)}")

    if rag_hits:
        blocks += ["", "DOCUMENT CONTEXT:"]
        used = 0
        for i, hit in enumerate(rag_hits, 1):
            label = f"[Doc {i}] {hit.source} (chunk #{hit.chunk_index})"
            entry = f"{label}: {hit.text}"
            if used + len(entry) > max_context_chars and used > 0:
                blocks.append("... (additional chunks omitted to fit context budget)")
                break
            allowed = max_context_chars - used
            if len(entry) > allowed:
                entry = entry[:allowed].rstrip() + " ...[truncated]"
            blocks.append(entry)
            used += len(entry)

    blocks += ["", f"USER QUESTION: {question}", "ANSWER:"]
    return "\n".join(blocks)


def normalize_citations(text: str) -> str:
    """Normalize full-width citation brackets emitted by some models to ASCII [Data N]/[Doc N]."""
    return re.sub(
        r"[【\[]\s*(Data|Doc)\s+(\d+)\s*[】\]]",
        lambda m: f"[{m.group(1)} {m.group(2)}]",
        text,
    )


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object from fenced or bare LLM output."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I).strip()
    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No JSON object found in LLM output")
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(cleaned[start:])
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj
