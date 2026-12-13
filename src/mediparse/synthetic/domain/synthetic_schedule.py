"""Společný deterministický rozvrh syntetických entit zpráv."""

from __future__ import annotations

from operator import itemgetter
from typing import TYPE_CHECKING

from mediparse.domain.icd import IcdVersion

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.icd import IcdCode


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


def scheduled_codes(
    discharge: Sequence[Mapping[str, str]],
    versions: Mapping[int, IcdVersion],
    schedule: Sequence[
        tuple[int, tuple[IcdCode, str | None], tuple[IcdCode, str | None]]
    ],
    sequences: Mapping[str, int],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Přiřadí kódy podle rozvrhu a naváže na pořadí hospitalizací.

    Returns:
        Řádky kódů a číselník použitých dvojic kódu a verze.
    """
    rows = []
    dictionary = {}
    sequences = dict(sequences)
    for step, nine, ten in schedule:
        for note, version in scheduled_notes(discharge, versions, step):
            code, title = nine if version is IcdVersion.NINE else ten
            hadm = note["hadm_id"]
            sequences[hadm] = sequences.get(hadm, 0) + 1
            pair = {"icd_code": code.code, "icd_version": str(code.version.value)}
            rows.append({
                **pair,
                "subject_id": note["subject_id"],
                "hadm_id": hadm,
                "seq_num": str(sequences[hadm]),
            })
            # Chybějící titul doplní kanárek: render musí skrýt kód pod prahem i jeho název.
            dictionary[code] = pair if title is None else {**pair, "long_title": title}
    return rows, list(dictionary.values())


def last_sequences(rows: Sequence[Mapping[str, str]]) -> dict[str, int]:
    """Najde nejvyšší pořadové číslo kódu každé hospitalizace.

    Returns:
        Poslední seq_num podle hospitalizace.
    """
    sequences: dict[str, int] = {}
    for row in rows:
        hadm = row["hadm_id"]
        sequences[hadm] = max(sequences.get(hadm, 0), int(row["seq_num"]))
    return sequences
