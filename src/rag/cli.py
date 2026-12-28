"""Command-line entry point for the Northstar RAG + semantic DWH project."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from importlib import import_module
from pathlib import Path

from rag import __version__
from rag.config import load_settings


def _todo(milestone: str) -> int:
    print(f"Not implemented yet (planned for {milestone}).", file=sys.stderr)
    return 2


def _print_rows(columns: list[str], rows: list[tuple], fmt: str = "table") -> None:
    if fmt == "json":
        print(json.dumps([dict(zip(columns, r)) for r in rows], default=str, indent=2))
        return
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(columns)
        for r in rows:
            w.writerow(["" if v is None else str(v) for v in r])
        print(buf.getvalue().rstrip())
        return
    str_rows = [["" if v is None else str(v) for v in r] for r in rows]
    widths = [max(len(c), *(len(r[i]) for r in str_rows)) if str_rows else len(c)
              for i, c in enumerate(columns)]
    print(" | ".join(c.ljust(w) for c, w in zip(columns, widths)))
    print("-+-".join("-" * w for w in widths))
    for r in str_rows:
        print(" | ".join(v.ljust(w) for v, w in zip(r, widths)))


def cmd_dwh_build(args: argparse.Namespace) -> int:
    from rag.dwh.etl import build_dwh

    report = build_dwh(load_settings(), reseed=args.reseed)
    print(f"Built {report['build_id']} in {report['elapsed_s']}s "
          f"(reseeded={report['reseeded']}, built_at={report['built_at']})")
    rows = [(t, info["rows"], info["files"], info["bytes"])
            for t, info in report["tables"].items()]
    _print_rows(["table", "rows", "files", "bytes"], rows)
    return 0


def cmd_dwh_status(args: argparse.Namespace) -> int:
    from rag.dwh.admin import status

    st = status(load_settings())
    print(f"build_id: {st['build_id']}  built_at: {st['built_at']}")
    rows = [
        (view, info["rows"], info.get("files", ""), info.get("bytes", ""),
         info.get("date_min", ""), info.get("date_max", ""))
        for view, info in st["tables"].items()
    ]
    _print_rows(["view", "rows", "files", "bytes", "date_min", "date_max"], rows)
    return 0


def cmd_dwh_files(args: argparse.Namespace) -> int:
    from rag.dwh.admin import files

    info = files(load_settings(), args.table)
    _print_rows(["file", "rows", "row_groups", "bytes"],
                [(x["file"], x["rows"], x["row_groups"], x["bytes"]) for x in info])
    return 0


def cmd_dwh_verify(args: argparse.Namespace) -> int:
    from rag.dwh.admin import verify

    checks = verify(load_settings())
    _print_rows(["check", "passed", "detail"], [(c.name, c.passed, c.detail) for c in checks])
    return 0 if all(c.passed for c in checks) else 1


def cmd_dwh_sql(args: argparse.Namespace) -> int:
    from rag.dwh.admin import run_sql

    cols, rows = run_sql(load_settings(), args.query)
    if rows:
        _print_rows(cols, rows, args.format)
    else:
        print("(0 rows)")
    return 0


def _parse_cli_value(raw: str):
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _parse_cli_filter(spec: str) -> dict:
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Filter must be field:op:value (got '{spec}')")
    field, op, raw = parts
    if op == "in":
        value = [_parse_cli_value(v.strip()) for v in raw.split(",")]
    elif op == "between":
        value = [_parse_cli_value(v.strip()) for v in raw.split("..", 1)]
    else:
        value = _parse_cli_value(raw)
    return {"field": field, "op": op, "value": value}


def cmd_semantic_list(args: argparse.Namespace) -> int:
    from rag.semantic.model import load_model

    reg = load_model()
    print("METRICS")
    _print_rows(
        ["metric", "type", "definition", "description"],
        [(m.name, "ratio" if m.is_ratio else f"base ({m.dataset})",
          f"{m.numerator}/{m.denominator}" if m.is_ratio else m.expr, m.description)
         for m in reg.metrics.values()],
    )
    print("\nDIMENSIONS")
    _print_rows(
        ["dimension", "type", "scope", "label"],
        [(d.name, "time" if d.time else "dimension",
          ",".join(d.datasets) if d.datasets else ("all facts" if not d.time else ",".join(d.fact_maps)),
          d.label)
         for d in reg.dimensions.values()],
    )
    return 0


def cmd_semantic_describe(args: argparse.Namespace) -> int:
    from rag.semantic.model import load_model

    reg = load_model()
    name = args.name
    if name in reg.metrics:
        m = reg.metrics[name]
        rows = [
            ("type", "ratio" if m.is_ratio else "base metric"),
            ("dataset", m.dataset or "-"),
            ("expression", f"{m.numerator} / {m.denominator}" if m.is_ratio else str(m.expr)),
            ("static filter", m.filter or "-"),
            ("description", m.description),
        ]
        _print_rows(["property", "value"], rows)
        return 0
    if name in reg.dimensions:
        d = reg.dimensions[name]
        rows = [
            ("type", "time dimension" if d.time else "dimension"),
            ("label", d.label),
            ("grains", ", ".join(d.grains) if d.grains else "-"),
            ("maps", str(d.fact_maps) if d.time else str(d.default_dataset) + "." + str(d.default_column)),
            ("scope", ", ".join(d.datasets) if d.datasets else "all facts"),
        ]
        _print_rows(["property", "value"], rows)
        return 0
    print(f"Unknown metric or dimension '{name}'", file=sys.stderr)
    return 1


def cmd_semantic_check(args: argparse.Namespace) -> int:
    from rag.config import load_settings
    from rag.dwh.connection import connect_read
    from rag.semantic.model import load_model, validate_against_duckdb

    s = load_settings()
    reg = load_model()
    con = connect_read(s.path(s.dwh_catalog_db), s.duckdb_memory_limit)
    try:
        errors = validate_against_duckdb(reg, con)
    finally:
        con.close()
    if errors:
        for e in errors:
            print(f"FAIL: {e}")
        return 1
    print(f"OK: {len(reg.datasets)} datasets, {len(reg.dimensions)} dimensions, "
          f"{len(reg.metrics)} metrics validated against live DuckDB views (PKs unique).")
    return 0


def cmd_semantic_query(args: argparse.Namespace) -> int:
    from rag.semantic.engine import SemanticLayer
    from rag.semantic.query import SemanticQuery

    if bool(args.start) != bool(args.end):
        raise ValueError("--start and --end must be provided together")
    data = {
        "metrics": args.metric,
        "dimensions": args.by or [],
        "filters": [_parse_cli_filter(f) for f in (args.filter or [])],
        "order_by": [
            {"field": o.rsplit(":", 1)[0], "direction": o.rsplit(":", 1)[1] if ":" in o else "desc"}
            for o in (args.order_by or [])
        ],
        "limit": args.limit,
    }
    if args.grain:
        data["time_grain"] = args.grain
    if args.start:
        data["time_range"] = {"start": args.start, "end": args.end}

    layer = SemanticLayer(load_settings())
    result = layer.execute(SemanticQuery.from_dict(data, layer.registry))
    if result.rows:
        _print_rows(result.columns, result.rows, args.format)
    else:
        print("(0 rows)")
    if args.show_sql:
        print(f"\n-- SQL (build {result.build_id})\n{result.sql}")
    print(f"\n[{result.build_id}] {', '.join(result.tables)} | {result.row_count} rows | {result.elapsed_ms} ms")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from rag.chunking import chunk_text
    from rag.loaders import extract_text
    from rag.rag import RAGIndex, _source_label
    from rag.store import VectorStore

    s = load_settings()
    paths = [Path(args.path)]
    if args.dry_run:
        from rag.loaders import UnsupportedFileError

        total = 0
        files = 0
        ignored: list[str] = []
        for p in paths:
            if p.is_file() and p.suffix.lower() != ".txt":
                raise UnsupportedFileError(f"Only .txt files are supported: {p}")
            if not p.exists():
                raise FileNotFoundError(p)
            targets = [p] if p.is_file() else sorted(p.rglob("*"))
            for f in targets:
                if not f.is_file():
                    continue
                if f.suffix.lower() != ".txt":
                    ignored.append(str(f))
                    continue
                n = len(chunk_text(extract_text(f), s.chunk_size, s.chunk_overlap))
                print(f"  {_source_label(f)}: {n} chunks (dry-run)")
                total += n
                files += 1
        if args.strict and ignored:
            raise UnsupportedFileError(
                f"Found {len(ignored)} non-.txt file(s) with --strict: {ignored[:5]}"
            )
        print(f"Dry run: {files} .txt files -> {total} chunks (0 embeddings)")
        if ignored:
            print(f"Skipped {len(ignored)} non-.txt file(s) (only .txt supported).")
        return 0

    index = RAGIndex(s, store=VectorStore(s.path(s.rag_db_path)))
    report = index.ingest_paths(paths, dry_run=False, strict=args.strict, rebuild=args.rebuild)
    for r in report["files"]:
        status = "skip" if r.skipped else ("replace" if r.old_chunks else "new")
        print(f"  {Path(r.source).name}: {r.chunks} chunks ({status})")
    print(f"Ingested {report['updated']} file(s), skipped {report['skipped']}, "
          f"{report['total_chunks']} chunks total")
    if report["ignored"]:
        print(f"Skipped {len(report['ignored'])} non-.txt file(s) (only .txt supported).")
    return 0


def cmd_ingest_text(args: argparse.Namespace) -> int:
    from rag.rag import RAGIndex

    text = sys.stdin.read() if args.text == "-" else args.text
    index = RAGIndex(load_settings())
    stats = index.ingest_text(text, args.source, file_type="text")
    print(f"[{args.source}] {'skipped' if stats.skipped else 'ingested'} "
          f"({stats.chunks} chunks)")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from rag.rag import RAGIndex

    index = RAGIndex(load_settings())
    hits = index.retrieve(args.query, args.k)
    if args.json:
        print(json.dumps(
            [{"source": h.source, "chunk_index": h.chunk_index, "score": round(h.score, 4), "text": h.text}
             for h in hits],
            indent=2,
        ))
        return 0
    if not hits:
        print("(no chunks in index; run `rag ingest data/sample_docs`)")
        return 0
    for i, h in enumerate(hits, 1):
        print(f"[{i}] {Path(h.source).name} (chunk #{h.chunk_index}) score={h.score:.4f}")
        preview = h.text[:320].replace("\n", " ")
        print(f"    {preview}{'...' if len(h.text) > 320 else ''}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from rag.llm import LLMError
    from rag.pipeline import Pipeline
    from rag.router import RouterError

    pipeline = Pipeline(load_settings(), llm_backend=args.llm, llm_model=args.model)
    try:
        answer = pipeline.ask(
            args.question, source=args.source, k=args.k,
        )
    except (RouterError, LLMError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if pipeline.last_trace.stages:
            print("Stages: " + " | ".join(
                f"{k}={v}" for k, v in pipeline.last_trace.stages.items()
            ), file=sys.stderr)
        return 1

    trace = pipeline.last_trace
    if args.json:
        print(json.dumps({
            "answer": answer.text,
            "route": answer.route,
            "sources": answer.sources,
            "sql": answer.sql,
            "semantic_query": answer.semantic_query,
            "tokens": answer.tokens,
            "llm_backend": answer.llm_backend,
            "trace": trace.to_dict(),
        }, indent=2, default=str))
        return 0

    print(answer.text)
    if answer.sources:
        print("\nSources:")
        for s in answer.sources:
            print(f"  {s}")
    if args.show_sql and answer.sql:
        print(f"\n-- SQL (build {trace.dwh_result.build_id if trace.dwh_result else ''})")
        print(answer.sql)
    if args.show_context:
        if trace.rag_query:
            print(f"\n-- RAG query: {trace.rag_query}")
        if trace.reason:
            print(f"-- Route reason: {trace.reason}")
    status = (f"route={answer.route} llm={answer.llm_backend} "
              f"tokens={answer.tokens.get('total', 0)}")
    if trace.dwh_result:
        status += f" build={trace.dwh_result.build_id}"
    print(status, file=sys.stderr)
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from rag.llm import describe_models

    info = describe_models(load_settings())
    print(f"Default backend: {info['default_backend']}  fallback: {info['fallback']}")
    _print_rows(
        ["backend", "model", "ready", "note"],
        [(b["name"], b["model"], b["ready"], b["note"]) for b in info["backends"]],
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from rag.eval import (
        format_report,
        load_questions,
        run_e2e,
        run_retrieval,
        run_semantic,
        save_report,
    )

    offline = args.offline or args.llm == "fake"
    if args.mode == "e2e" and not (args.yes or offline):
        print(
            "Live e2e eval calls a free-tier LLM (Groq cap: 100 requests/day). "
            "Pass --yes to confirm, or --offline / --llm fake for the zero-LLM baseline.",
            file=sys.stderr,
        )
        return 2

    questions = load_questions()
    if args.limit:
        questions = questions[:args.limit]
    settings = load_settings()
    if args.mode == "retrieval":
        summary = run_retrieval(settings, questions, k=args.k)
    elif args.mode == "semantic":
        summary = run_semantic(settings, questions)
    else:
        delay = args.delay if args.delay is not None else (0.0 if offline else 6.2)
        summary = run_e2e(settings, questions, llm_preferred=args.llm if not offline else None,
                          offline=offline, delay=delay, k=args.k)

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(format_report(summary))
    path = save_report(summary, Path(args.out) if args.out else None)
    print(f"Report: {path}", file=sys.stderr)
    return 0 if summary["passed"] == summary["total"] else 1


def cmd_doctor(args: argparse.Namespace) -> int:
    from rag.llm import LLMError, build_llm_client

    s = load_settings()
    print(f"Northstar {__version__}")
    print(f"  project root:      {s.path('.')}")
    print(f"  python:            {sys.version.split()[0]}")
    print(f"  RAG db:            {s.path(s.rag_db_path)}")
    print(f"  DWH catalog:       {s.path(s.dwh_catalog_db)}")
    print(f"  DWH lake:          {s.path(s.dwh_root)}")
    print(f"  LLM backend:       {s.llm_backend} (model: {s.groq_model if s.llm_backend == 'groq' else s.opencode_model})")
    print(f"  GROQ_API_KEY:      {'set' if s.groq_api_key else 'not set'}")
    print(f"  LLM fallback:      {s.llm_fallback or 'none'}")
    for mod in ("duckdb", "fastembed", "numpy", "httpx", "yaml", "dotenv"):
        try:
            import_module(mod)
            print(f"  import {mod:<10} OK")
        except ImportError as exc:
            print(f"  import {mod:<10} MISSING ({exc})")
            return 1
    if args.ping_llm:
        try:
            client = build_llm_client(s)
            resp = client.generate("Reply with the single word OK.", max_tokens=128)
            print(f"  ping LLM:          OK ({resp.backend} / {resp.model}): {resp.text[:60]}")
        except LLMError as exc:
            print(f"  ping LLM:          FAILED ({exc})")
            return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rag",
        description="Local CLI: text-only RAG + Parquet/DuckDB semantic DWH.",
    )
    p.add_argument("--version", action="version", version=f"rag {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("doctor", help="Check environment, config, and dependencies")
    sp.add_argument("--ping-llm", action="store_true", help="Also test the configured LLM backend")
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("dwh", help="Build and inspect the Parquet DWH")
    dwh_sub = sp.add_subparsers(dest="dwh_command", required=True)

    c = dwh_sub.add_parser("build", help="Seed CSVs -> Parquet -> views")
    c.add_argument("--reseed", action="store_true", help="Regenerate source CSVs from seed 42")
    c.set_defaults(func=cmd_dwh_build)

    c = dwh_sub.add_parser("status", help="Show table/view row counts and file stats")
    c.set_defaults(func=cmd_dwh_status)

    c = dwh_sub.add_parser("files", help="Show per-file Parquet stats for a table")
    c.add_argument("table")
    c.set_defaults(func=cmd_dwh_files)

    c = dwh_sub.add_parser("verify", help="Run PK/FK/reconciliation checks")
    c.set_defaults(func=cmd_dwh_verify)

    c = dwh_sub.add_parser("sql", help="Run ad-hoc read-only SQL over marts/raw views")
    c.add_argument("query")
    c.add_argument("--format", choices=["table", "csv", "json"], default="table")
    c.set_defaults(func=cmd_dwh_sql)

    sp = sub.add_parser("semantic", help="Inspect and query the YAML semantic layer")
    sem_sub = sp.add_subparsers(dest="semantic_command", required=True)

    c = sem_sub.add_parser("list", help="List metrics and dimensions")
    c.set_defaults(func=cmd_semantic_list)

    c = sem_sub.add_parser("describe", help="Describe one metric or dimension")
    c.add_argument("name")
    c.set_defaults(func=cmd_semantic_describe)

    c = sem_sub.add_parser("check", help="Validate model against live DuckDB views")
    c.set_defaults(func=cmd_semantic_check)

    c = sem_sub.add_parser("query", help="Execute a deterministic semantic query")
    c.add_argument("--metric", action="append", required=True)
    c.add_argument("--by", action="append")
    c.add_argument("--grain", choices=["day", "week", "month", "quarter", "year"])
    c.add_argument("--start", help="YYYY-MM-DD (requires --end)")
    c.add_argument("--end", help="YYYY-MM-DD (requires --start)")
    c.add_argument("--filter", action="append", help="field:op:value (in: a,b; between: a..b)")
    c.add_argument("--order-by", action="append", help="field:asc|desc")
    c.add_argument("--limit", type=int, default=50)
    c.add_argument("--format", choices=["table", "csv", "json"], default="table")
    c.add_argument("--show-sql", action="store_true")
    c.set_defaults(func=cmd_semantic_query)

    sp = sub.add_parser("ingest", help="Ingest .txt files into the RAG index")
    sp.add_argument("path", nargs="?", default="data/sample_docs")
    sp.add_argument("--rebuild", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--strict", action="store_true")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("ingest-text", help="Ingest a raw text string into the RAG index")
    sp.add_argument("--source", required=True)
    sp.add_argument("--text", required=True, help="Text string, or '-' to read from stdin")
    sp.set_defaults(func=cmd_ingest_text)

    sp = sub.add_parser("search", help="Retrieve top-k chunks (no LLM calls)")
    sp.add_argument("query")
    sp.add_argument("--k", type=int)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("ask", help="Answer a question using the DWH, RAG, or both")
    sp.add_argument("question")
    sp.add_argument("--source", choices=["auto", "dwh", "rag", "hybrid"], default="auto")
    sp.add_argument("--llm", choices=["groq", "opencode"])
    sp.add_argument("--model")
    sp.add_argument("--k", type=int)
    sp.add_argument("--show-sql", action="store_true")
    sp.add_argument("--show-context", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_ask)

    sp = sub.add_parser("models", help="List configured/available LLM models")
    sp.set_defaults(func=cmd_models)

    sp = sub.add_parser("eval", help="Evaluate retrieval, semantic compiler, or E2E answers")
    sp.add_argument("--mode", choices=["retrieval", "semantic", "e2e"], default="retrieval")
    sp.add_argument("--llm", choices=["groq", "opencode", "fake"])
    sp.add_argument("--limit", type=int)
    sp.add_argument("--yes", action="store_true")
    sp.add_argument("--offline", action="store_true", help="E2E with deterministic fake LLM")
    sp.add_argument("--k", type=int)
    sp.add_argument("--delay", type=float, help="Seconds between live e2e questions (default 6.2)")
    sp.add_argument("--out", help="Write full JSON report to this path")
    sp.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    sp.set_defaults(func=cmd_eval)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
