"""Shared fixtures for offline tests."""

from __future__ import annotations

import pytest

from rag.config import Settings
from rag.dwh.etl import build_dwh


@pytest.fixture
def tmp_settings(tmp_path) -> Settings:
    return Settings(
        dwh_root=str(tmp_path / "lake"),
        dwh_catalog_db=str(tmp_path / "dwh_catalog.duckdb"),
        rag_db_path=str(tmp_path / "index" / "rag.duckdb"),
    )


@pytest.fixture
def built_dwh(tmp_settings, tmp_path):
    seed_dir = tmp_path / "seed"
    return build_dwh(tmp_settings, reseed=True, seed_dir=seed_dir)
