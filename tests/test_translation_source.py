"""Pravidla exportu zdroje překladu."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mediparse.application.translation_source import TranslationSourceExport
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Iterable


def test_existing_entries_refuse_export() -> None:
    """Neprázdný export se odmítne před zápisem."""
    notes, export = Mock(), Mock()
    export.has_entries.return_value = True
    with pytest.raises(InvalidInputError, match=r"^Výstupní adresář není prázdný\.$"):
        TranslationSourceExport(notes, export).run()
    export.write.assert_not_called()
    notes.batches.assert_not_called()


def test_export_chains_batches_in_order_and_returns_written_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Zapisovač dostane zprávy všech dávek v původním pořadí."""
    caplog.set_level(logging.INFO)
    notes, export = Mock(), Mock()
    notes.batches.return_value = [[("a", "first")], [], [("b", "second")]]
    export.has_entries.return_value = False
    received = []

    def write(rows: Iterable[tuple[str, str]]) -> int:
        received.extend(rows)
        return 7

    export.write.side_effect = write
    assert TranslationSourceExport(notes, export).run() == 7
    assert received == [("a", "first"), ("b", "second")]
    assert caplog.messages == ["Zapsáno 7 zpráv."]
