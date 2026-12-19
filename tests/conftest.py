"""Shared pytest fixtures for Dataset Doctor."""

from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    """Return the path to tests/fixtures."""
    return FIXTURES_DIR
