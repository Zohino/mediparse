"""Načtení nastavení a delegace měření tokenů."""

from unittest.mock import Mock

from mediparse.application.note_tokens import NoteTokensMeasurement
from tests.note_tokens_support import NOTES, FakeSplitter


def test_measurement_writes_loaded_settings_and_counts_all_tables() -> None:
    """Dvě tabulky se třemi a dvěma zprávami dávají pět měření."""
    first, second = Mock(), Mock()
    first.batches.return_value = [NOTES[:3]]
    second.batches.return_value = [NOTES[:2]]
    counter = Mock()
    counter.lengths.side_effect = lambda texts: [len(text.split()) for text in texts]
    tokenization = Mock(
        xlmr=counter,
        mdeberta=counter,
        translategemma=counter,
        parallel=(),
        splitter=FakeSplitter(),
    )
    source = Mock()
    source.load.return_value = tokenization
    pairs = Mock()
    pairs.read.return_value = []
    sink = Mock()
    count = NoteTokensMeasurement(
        {"a": first, "b": second}, {}, pairs, Mock(), source
    ).measure(sink)
    assert count == 5
    sink.settings.assert_called_once_with(tokenization.infos, tokenization.prompt)
