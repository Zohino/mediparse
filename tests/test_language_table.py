"""Jazykový kontrakt paměťové tabulky modelových kroků."""

from unittest.mock import Mock

import pytest

from mediparse.application.language_table import LanguageTable
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language


@pytest.mark.parametrize("method", ["read", "read_patients"])
def test_table_refuses_other_language(method: str) -> None:
    """Jiný jazyk se odmítne bez identifikátorů, správný zachová pořadí."""
    cs = InputNote("123-DS-1", 123, Language.CS, "syntetická zpráva", frozenset())
    second = InputNote("789-DS-1", 789, Language.CS, "další zpráva", frozenset())
    en = InputNote("456-DS-1", 456, Language.EN, "synthetic note", frozenset())
    table = Mock(
        read=Mock(return_value=(cs, en)), read_patients=Mock(return_value=(cs, en))
    )
    wrapped = LanguageTable(table, Language.CS)
    args = () if method == "read" else (frozenset({123, 456, 789}),)
    with pytest.raises(InvalidInputError) as error:
        getattr(wrapped, method)(*args)
    assert "en" in str(error.value)
    assert "cs" in str(error.value)
    for note in (cs, en):
        assert note.note_id not in str(error.value)
        assert str(note.subject_id) not in str(error.value)
    table.read.return_value = (cs, second)
    table.read_patients.return_value = (cs, second)
    assert getattr(wrapped, method)(*args) == (cs, second)
