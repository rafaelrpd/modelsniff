"""Shared fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture
def tmpfile(tmp_path: Path):
    def make(name: str) -> Path:
        target = tmp_path / name
        return target

    return make
