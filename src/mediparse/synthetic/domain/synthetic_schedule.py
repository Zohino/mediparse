"""Společný deterministický rozvrh syntetických entit zpráv."""

from __future__ import annotations

from operator import itemgetter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.icd import IcdVersion


def scheduled_notes(
    discharge: Sequence[Mapping[str, str]],
    versions: Mapping[int, IcdVersion],
    step: int,
) -> list[tuple[Mapping[str, str], IcdVersion]]:
    """Vybere každou step-tou zprávu v pořadí identifikátorů.

    Returns:
        Vybrané zprávy s érou pacienta.
    """
    return [
        (note, versions[int(note["subject_id"])])
        for index, note in enumerate(sorted(discharge, key=itemgetter("note_id")))
        if index % step == 0
    ]
