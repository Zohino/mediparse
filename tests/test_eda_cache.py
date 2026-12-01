"""Publikace cache až po úspěšném uzavření zapisovače."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.eda_cache import CACHE_FILE, EdaCache, is_current

if TYPE_CHECKING:
    from pathlib import Path


def test_writer_close_failure_does_not_publish_cache(tmp_path: Path) -> None:
    """Chyba při dokončení artefaktu nesmí zplatnit rozpracovanou cache."""
    failing_writer = MagicMock()
    failing_writer.__exit__.side_effect = InvalidInputError("Nedokončený artefakt.")

    def writer(path: Path) -> MagicMock:
        (path / "artifact").write_bytes(b"unfinished")
        return failing_writer

    directory = tmp_path / "cache"
    artifacts = ("artifact",)
    cache = EdaCache(directory, artifacts, lambda: "k", writer)
    with (
        pytest.raises(InvalidInputError, match="Nedokončený artefakt"),
        cache.pending("k"),
    ):
        pass

    assert not is_current(directory, "k", artifacts)
    assert not (directory / CACHE_FILE).exists()
