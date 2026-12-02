"""Načtení nastavení a delegace měření tokenů."""

from unittest.mock import Mock

import pytest

from mediparse.application.note_tokens import MeasureNoteTokens, NoteTokensMeasurement
from tests.note_tokens_support import NOTES, FakeSplitter
from tests.section_support import REPOSITORY_LEXICON


def test_measurement_writes_loaded_settings_and_counts_all_tables() -> None:
    """Dvě tabulky se třemi a dvěma zprávami dávají pět měření."""
    first, second = Mock(), Mock()
    first.batches.return_value = [NOTES[:3]]
    second.batches.return_value = [NOTES[:2]]
    counter = Mock()
    counter.lengths.side_effect = lambda texts: [len(text.split()) for text in texts]
    tokenization = Mock(
        counters=(("test", counter),),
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


@pytest.mark.parametrize("offset", [-1, 1])
@pytest.mark.parametrize("invalid_counters", [(0,), (1,), (0, 1)])
def test_measurement_refuses_missing_or_extra_lengths(
    offset: int, invalid_counters: tuple[int, ...]
) -> None:
    """Každé počítadlo musí vrátit právě jednu délku na zprávu."""
    source = Mock()
    source.batches.return_value = [NOTES]
    counters = []
    for index in range(2):
        count = len(NOTES) + (offset if index in invalid_counters else 0)
        counters.append((str(index), Mock(lengths=Mock(return_value=[1] * count))))
    use_case = MeasureNoteTokens(
        texts={"discharge": source},
        samples={},
        counters=counters,
        parallel_tokenizers=(),
        splitter=FakeSplitter(),
        sink=Mock(),
        lexicon=REPOSITORY_LEXICON,
    )
    with pytest.raises(ValueError, match="zip"):
        use_case.run([])
