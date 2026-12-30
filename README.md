# Northstar Robotics — Local RAG + Semantic DWH CLI

A local, CLI-only training/assessment project that combines **from-scratch text RAG**
over `.txt` documents with a **local Parquet + DuckDB DWH** exposed through a
**YAML semantic layer**. Queries use two sources — structured DWH facts and narrative
documents — routed by a free LLM. No LangChain, LlamaIndex, Docker, Iceberg, web UI,
or application HTTP API.

The business domain is fictional **Northstar Robotics** (home robots, industrial arms,
chargers, accessories). Shared codes `WP-HOME-2025`, `WP-IND-2024`, `EB-07`,
`B2025-14`, `OVERHEAT` and canary facts `26 months`, `14 → 20 months`, `7.4 N·m`
connect the structured rows to the document corpus.

---

## Quickstart

Requires macOS with `uv` (`brew install uv`). Python 3.12 is pinned by `.venv`/`uv.lock`.

```bash
uv sync
uv run rag doctor                 # env, config, imports
uv run rag dwh build              # deterministic seed 42 -> CSV -> Hive-partitioned Parquet -> views
uv run rag ingest data/sample_docs  # 16 .txt files -> 20 chunks, local ONNX embeddings -> DuckDB VSS
uv run rag models                 # configured LLM backends and readiness
uv run rag ask "How many OVERHEAT claims were filed for XR-4 and what does EB-07 require?"
```

`data/`, `.env`, and `eval/results/` are gitignored; generated DWH/views/index are never committed.

### Free LLM options

| Backend | Model (default) | Requirements | Limits / notes |
|---|---|---|---|
| `groq` (default) | `openai/gpt-oss-20b` | Free key from console.groq.com in `.env` as `GROQ_API_KEY` | 10 RPM / 100 RPD / 8K TPM; 429 handled with clear retry hints; `GROQ_REASONING_EFFORT=low` keeps hidden reasoning from truncating JSON |
| `opencode` | `deepseek-v4.1-flash-free` | Signed-in local OpenCode desktop app (`opencode-cli api post /api/experimental/generate/text`) | Zero retention; free models are temporary/experimental and share a free quota |

Copy `.env.example` to `.env` and set `GROQ_API_KEY`, or select the OpenCode adapter:

```bash
uv run rag ask "Total revenue by region?" --llm opencode
# or enable automatic fallback on Groq 429:
echo 'LLM_FALLBACK=opencode' >> .env
uv run rag doctor --ping-llm
```

`uv run rag eval --mode retrieval` and `--mode semantic` need **no API key**.
`--mode e2e --offline` uses a deterministic fake LLM to exercise the full pipeline.

---

## Architecture

```
                         ┌──────────────────────────────────────────┐
 user question ─────────▶│ Router / planner (LLM, 1 repair retry)   │
                         │ catalog spec (~540 tokens) + JSON schema │
                         └───────────┬──────────────────┬───────────┘
                                     │ SemanticQuery    │ rag_query
                                     ▼                  │
                 ┌───────────────────────────────┐      │
                 │ YAML semantic layer           │      │
                 │ model.yaml -> validator ->    │      │
                 │ per-fact CTE compiler ->      │      │
                 │ read-only DuckDB on Parquet   │      │
                 └───────────┬───────────────────┘      │
                             │ CSV preview (<=15 rows)  │ enrich with <=4 DWH codes
                             │ [Data 1]                 ▼
                             │            ┌──────────────────────────────┐
                             │            │ text-only RAG (str->list[str])│
                             │            │ .txt loader -> recursive      │
                             │            │ chunker -> BGE-small ONNX     │
                             │            │ -> DuckDB FLOAT[384] -> VSS   │
                             │            │ HNSW cosine top-k -> [Doc N]  │
                             │            └──────────────┬───────────────┘
                             └───────────────┬───────────┘
                                             ▼
                              Grounded synthesis LLM (capped 4500 chars)
                              -> answer + [Data N]/[Doc N] citations or refusal
```

### Key design rules

- **No LLM-written SQL.** The LLM emits a structured `SemanticQuery` JSON validated
  against `semantic/model.yaml`: known metrics/dimensions/filters, dimension-only
  filters, low-cardinality allowed values, conformed `period` grain, `limit <= 200`.
- **No fan-out inflation.** Each fact is aggregated in its own CTE with `many_to_one`
  dimension joins only; aggregated CTEs meet via `FULL OUTER JOIN` on dimension keys.
  Ratios use `NULLIF` division and `FILTER (WHERE ...)` for metric-scoped static filters.
- **Bound parameters.** All user/LLM literals are `?` parameters; DuckDB connection is
  read-only with `PRAGMA threads=1` for deterministic floating-point sums.
- **Text-only RAG core.** `chunk_text(str, size, overlap) -> list[str]`; loader accepts
  only `.txt` (UTF-8/BOM/CRLF normalized), no page numbers, no metadata side-channels.
  Incremental SHA-256 hash ingest; embedding model/dim is pinned in DuckDB `meta`,
  and embeddings are indexed by a VSS HNSW cosine index (`data/index/rag.duckdb`,
  rebuilt lazily after writes; VSS is auto-installed on first use).
- **Ordered hybrid execution.** Deterministic DWH first → ≤4 distinct short values from
  `product_id`, `policy_code`, `bulletin_code`, `failure_code`, `batch_code` appended to
  the RAG query (≤160 chars) → grounded synthesis. If one stage fails, the answer can
  still be synthesized from the surviving evidence; with no evidence, the refusal text
  is returned without a synthesis call.
- **Refusal exact string:** `"I don't have enough information in the available data and documents to answer that."`

---

## CLI reference

| Command | Purpose |
|---|---|
| `rag doctor [--ping-llm]` | Check config, imports, and optionally live LLM connectivity |
| `rag dwh build [--reseed]` | Generate seed 42 CSVs, build Parquet folders atomically, refresh DuckDB views |
| `rag dwh status` | View row counts, Parquet file counts/bytes, date ranges |
| `rag dwh files <table>` | Per-file Parquet stats (`parquet_metadata`) |
| `rag dwh verify` | PK/FK/reconciliation checks |
| `rag dwh sql "<query>" [--format table\|csv\|json]` | Ad-hoc read-only SQL over `marts.*` / `raw_*` views |
| `rag semantic list` / `describe <name>` | Inspect metrics and dimensions |
| `rag semantic check` | Validate `model.yaml` against live views and PK uniqueness |
| `rag semantic query --metric ... [--by ...] [--grain ...] [--start ... --end ...] [--filter field:op:value] [--show-sql]` | Execute a deterministic semantic query |
| `rag ingest [path] [--dry-run] [--strict] [--rebuild]` | Ingest `.txt` files; non-`.txt` files are skipped with a count (`--strict` fails) |
| `rag ingest-text --source <label> --text "<text or ->"` | Ingest an arbitrary plain string |
| `rag search "<query>" [--k N] [--json]` | DuckDB VSS HNSW cosine top-k retrieval (no LLM) |
| `rag ask "<question>" [--source auto\|dwh\|rag\|hybrid] [--llm groq\|opencode] [--model ...] [--k N] [--show-sql] [--show-context] [--json]` | Full two-source answer pipeline |
| `rag models` | Show configured backends, models, and readiness |
| `rag eval --mode retrieval\|semantic\|e2e [--llm ...] [--offline] [--k N] [--limit N] [--yes] [--json]` | Evaluate 36 questions and write JSON report to `eval/results/` |

Examples:

```bash
uv run rag semantic query --metric revenue --metric warranty_claim_rate \
  --by product_id --by period --grain month \
  --start 2025-07-01 --end 2026-06-30 \
  --filter product_id:in:XR-4 --show-sql

uv run rag ask "What warranty extension does EB-07 give for batch B2025-14?" \
  --source rag --llm opencode --show-context

uv run rag ingest-text --source "meeting-note" --text "Heatsink torque is 7.4 N·m."
```

---

## Data and corpus

- **DWH:** deterministic seed 42 → 12 products, 800 customers, 4250 orders, 585 claims
  (order window 2025-07-01 … 2026-06-30). Facts are Hive-partitioned Parquet folders
  (`order_year`/`order_month`, `claim_year`/`claim_month`), so DuckDB `EXPLAIN` shows
  `File Filters` partition pruning (e.g. `Scanning Files: 1/12`). Views are absolute-path
  `read_parquet` over the active `data/lake` folder, swapped atomically on build.
- **Semantic layer:** `semantic/model.yaml` — 4 datasets, 10 dimensions, 10 metrics
  (7 base + 3 ratios). `distinct_values()` caches low-cardinality allowed values by
  `build_id` for the compact catalog prompt.
- **Corpus:** `scripts/build_sample_corpus.py` generates 16 fictional `.txt` documents
  (20 chunks at `chunk_size=1000, overlap=150`) plus an intentionally ignored `README.md`
  to demonstrate the `.txt`-only loader.

---

## Evaluation

`eval/questions.jsonl` contains **36 questions**: 12 `dwh`, 12 `rag`, 8 `hybrid`,
4 out-of-scope `refuse`. Reports are written to gitignored `eval/results/<mode>-<ts>.json`
with per-route accuracy, check counts, per-stage status, and a `stage_failures` breakdown
(`route`, `semantic_query`, `dwh_execute`, `rag_retrieve`, `answer`, `exception`).

```bash
uv run pytest -q                              # 68 offline tests
uv run rag eval --mode retrieval               # recall@k + canary-in-context, 0 LLM
uv run rag eval --mode semantic                # gold SQL vs reference SQL + safety, 0 LLM
uv run rag eval --mode e2e --offline           # full pipeline, deterministic fake LLM
uv run rag eval --mode e2e --llm groq --yes    # live LLM (paced 6.2 s/question)
```

### Baseline results (local run)

| Experiment | Score | Details |
|---|---|---|
| `pytest -q` | 68/68 passed | Unit, golden SQL, injection, adapter, pipeline, eval gates |
| `eval --mode retrieval -k 4` | 20/20 passed | `any_doc_hit` 20/20, `canary_in_context` 20/20, full `doc_recall` 18/20 |
| `eval --mode retrieval -k 6` / `-k 8` | 20/20 passed | `doc_recall` 19/20 |
| `eval --mode retrieval -k 10` | 20/20 passed | `doc_recall` 20/20 |
| `eval --mode semantic` | 20/20 passed | 20 execute, 6/6 independent reference-SQL matches, 20 no-fact-to-fact-join, 20 bound params |
| `eval --mode e2e --offline -k 4` | 35/36 | route 36/36, refusal 4/4, DWH 20/20, RAG 20/20, 0 stage failures; 1 canary miss (`H07`, continuation chunk outside top-4) |
| `eval --mode e2e --offline -k 6` / `-k 8` | 36/36 | route 36/36, refusal 4/4, canaries 20/20, 0 stage failures |

The offline e2e baseline uses a deterministic heuristic router and gold semantic queries
with context-grounded canned answers: it validates **routing, compilation, retrieval,
enrichment, stage execution, citations, and refusal** — not free-form generation quality.
Live e2e answers require a real LLM; under Groq's 10 RPM / 100 RPD cap a full 36-question
run takes ~7 minutes (`--delay` default 6.2 s) and ~72 chat completions.

---

## Limitations

- English-only corpus and `BAAI/bge-small-en-v1.5` (384-dim) embeddings; no reranker,
  hybrid BM25, or query expansion. Small `k` can miss continuation chunks of split docs.
- Recursive character chunking ignores document structure beyond blank lines/sentences.
- Free LLM quotas are external and temporary; Groq 429s and OpenCode free-model rate
  limits are surfaced with actionable messages, and `LLM_FALLBACK=opencode` can bridge them.
- Semantic layer supports dimension-only filters, one conformed time dimension, and
  non-nested ratios; no ad-hoc metric expressions or fact-to-fact joins by design.
- No queuing/multi-user serving; single-process local CLI only.
