"""M0 smoke tests: package imports, config defaults, CLI surface."""

from rag import __version__
from rag.cli import build_parser
from rag.config import Settings, load_settings
from rag.types import ChunkHit, QueryResult, RoutePlan


def test_version():
    assert __version__ == "0.1.0"


def test_config_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-real-key")
    s = load_settings(tmp_path / ".env")
    assert s.llm_backend == "groq"
    assert s.groq_api_key == "test-not-a-real-key"
    assert s.chunk_size == 1000
    assert s.chunk_overlap == 150
    assert s.rag_top_k == 4
    assert s.rag_db_path == "data/index/rag.duckdb"
    assert s.path(s.rag_db_path).is_absolute()


def test_cli_parser_has_all_commands():
    parser = build_parser()
    assert parser.prog == "rag"
    help_text = parser.format_help()
    for cmd in ("doctor", "dwh", "semantic", "ingest", "ingest-text", "search", "ask", "models", "eval"):
        assert cmd in help_text


def test_doctor_runs_without_api_key(tmp_path, capsys, monkeypatch):
    from rag.cli import cmd_doctor

    # Empty env var wins over a real key in the developer's local .env (override=False).
    monkeypatch.setenv("GROQ_API_KEY", "")
    args = build_parser().parse_args(["doctor"])
    assert cmd_doctor(args) == 0
    out = capsys.readouterr().out
    assert "GROQ_API_KEY:      not set" in out
    assert "import duckdb" in out


def test_core_types():
    hit = ChunkHit(source="a.txt", chunk_index=0, text="hello", score=0.9)
    assert hit.source == "a.txt"
    qr = QueryResult(columns=["x"], rows=[(1,)], sql="SELECT 1")
    assert qr.row_count == 1
    assert RoutePlan(route="rag").route == "rag"
    assert isinstance(Settings(), Settings)
