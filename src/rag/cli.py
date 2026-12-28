"""Command-line entry point for the Northstar RAG + semantic DWH project."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from importlib import import_module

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


def cmd_doctor(args: argparse.Namespace) -> int:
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
    for name, help_text in [
        ("list", "List metrics and dimensions"),
        ("describe", "Describe one metric or dimension"),
        ("check", "Validate model against live DuckDB views"),
        ("query", "Execute a deterministic semantic query"),
    ]:
        c = sem_sub.add_parser(name, help=help_text)
        if name == "describe":
            c.add_argument("name")
        c.set_defaults(func=lambda _a: _todo("Milestone 2"))

    sp = sub.add_parser("ingest", help="Ingest .txt files into the RAG index")
    sp.add_argument("path", nargs="?", default="data/sample_docs")
    sp.add_argument("--rebuild", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--strict", action="store_true")
    sp.set_defaults(func=lambda _a: _todo("Milestone 3"))

    sp = sub.add_parser("ingest-text", help="Ingest a raw text string into the RAG index")
    sp.add_argument("--source", required=True)
    sp.add_argument("--text", required=True, help="Text string, or '-' to read from stdin")
    sp.set_defaults(func=lambda _a: _todo("Milestone 3"))

    sp = sub.add_parser("search", help="Retrieve top-k chunks (no LLM calls)")
    sp.add_argument("query")
    sp.add_argument("--k", type=int)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=lambda _a: _todo("Milestone 3"))

    sp = sub.add_parser("ask", help="Answer a question using the DWH, RAG, or both")
    sp.add_argument("question")
    sp.add_argument("--source", choices=["auto", "dwh", "rag", "hybrid"], default="auto")
    sp.add_argument("--llm", choices=["groq", "opencode"])
    sp.add_argument("--model")
    sp.add_argument("--k", type=int)
    sp.add_argument("--show-sql", action="store_true")
    sp.add_argument("--show-context", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=lambda _a: _todo("Milestone 4"))

    sp = sub.add_parser("models", help="List configured/available LLM models")
    sp.set_defaults(func=lambda _a: _todo("Milestone 4"))

    sp = sub.add_parser("eval", help="Evaluate retrieval, semantic compiler, or E2E answers")
    sp.add_argument("--mode", choices=["retrieval", "semantic", "e2e"], default="retrieval")
    sp.add_argument("--llm", choices=["groq", "opencode"])
    sp.add_argument("--limit", type=int)
    sp.add_argument("--yes", action="store_true")
    sp.set_defaults(func=lambda _a: _todo("Milestone 5"))

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
