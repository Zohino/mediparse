"""Složení překladu a vazba českého korpusu na plán."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict

from mediparse.domain.digest import text_sha256
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.note_text import DEID, deid_markers

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from datetime import datetime

    from mediparse.domain.translation_plan import Masking
    from mediparse.domain.translation_run import TranslationBatch, TranslationRunLine

_NUMBERED: Final = re.compile(r"\[\[\s*(\d+)\s*\]\]")


def restored_markers(text: str) -> str:
    """Změní každou značku [[n]], i s mezerami uvnitř a s libovolným číslem, na ___.

    Returns:
        Text se značkami ___.
    """
    return _NUMBERED.sub(DEID, text)


def joined_translation(parts: Sequence[str], masking: Masking | None = None) -> str:
    """Složí přeložené části do zprávy tak, jak ji zapisuje sběr překladů.

    Args:
        parts: Přeložené části zprávy v pořadí požadavků.
        masking: Maskování značek v překladu; když je nastaveno, vrátí se značky ___.

    Returns:
        Části bez okrajových mezer oddělené prázdným řádkem; řádky bez koncových
        mezer, text končí novým řádkem.
    """
    text = "\n\n".join(part.strip() for part in parts)
    if masking is not None:
        text = restored_markers(text)
    return "".join(f"{line.rstrip()}\n" for line in text.strip().splitlines())


@dataclass(frozen=True)
class PlannedPart:
    """Výstup části s očekávanými značkami a původním během."""

    text: str
    markers: int
    run: datetime


@dataclass(frozen=True)
class PlannedNote:
    """Zpráva plánu s otiskem originálu a přeloženými částmi."""

    note_id: str
    source_sha256: str
    parts: tuple[PlannedPart, ...]


class TranslationUsage(BaseModel):
    """Spotřeba všech běhů a dávek pracovního adresáře; dolní mez času GPU."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    load_gpu_hours: float
    translate_gpu_hours: float
    gpu_hours: float
    prompt_tokens: int
    output_tokens: int


class TranslationCorpusSummary(TranslationUsage):
    """Veřejné agregáty ověřeného českého korpusu bez textů a identifikátorů."""

    notes: int
    translated_notes: int
    quarantined_notes: int
    quarantine_rate: float
    quarantined_by_defect: dict[str, int]
    corpus_parts: int
    marker_mismatch_parts: int
    marker_mismatch_rate: float


COHORT_OUTSIDE_PLAN: Final = "kohorta mimo plán"
PLAN_OUTSIDE_COHORT: Final = "plán mimo kohortu"
SOURCE_CHANGED: Final = "změněný originál"
QUARANTINED_IN_CORPUS: Final = "karanténa v korpusu"
MISSING_TRANSLATION: Final = "chybějící překlad"
CORPUS_OUTSIDE_PLAN: Final = "korpus mimo plán"
QUARANTINE_OUTSIDE_PLAN: Final = "karanténa mimo plán"
TRANSLATION_CHANGED: Final = "změněný překlad"
LABELS_CHANGED: Final = "změněné labely"
UNKNOWN_OUTPUT_RUN: Final = "neznámý běh výstupu"
UNKNOWN_BATCH_RUN: Final = "neznámý běh dávky"
WRONG_ENGLISH_LANGUAGE: Final = "jiný jazyk originálu"
WRONG_CZECH_LANGUAGE: Final = "jiný jazyk překladu"
EMPTY_CORPUS: Final = "prázdný korpus"
EMPTY_PLAN: Final = "prázdný plán"
UNSORTED_STREAM: Final = "neseřazený proud"


def translation_usage(
    runs: Sequence[TranslationRunLine], batches: Sequence[TranslationBatch]
) -> TranslationUsage:
    """Sečte spotřebu včetně přepsaných výstupů.

    Returns:
        Doba načítání a překladu v GPU-hodinách a počty tokenů.

    Raises:
        InvalidInputError: Dávka odkazuje na neznámý běh.
    """
    known = {run.started for run in runs}
    if any(batch.run not in known for batch in batches):
        raise InvalidInputError(UNKNOWN_BATCH_RUN)
    load = sum(run.loaded_seconds for run in runs) / 3600
    translate = sum(batch.seconds for batch in batches) / 3600
    return TranslationUsage(
        load_gpu_hours=load,
        translate_gpu_hours=translate,
        gpu_hours=load + translate,
        prompt_tokens=sum(batch.prompt_tokens for batch in batches),
        output_tokens=sum(batch.output_tokens for batch in batches),
    )


def _ordered[N: (PlannedNote, InputNote)](notes: Iterable[N]) -> Iterator[N]:
    previous: str | None = None
    for note in notes:
        if previous is not None and note.note_id <= previous:
            raise InvalidInputError(UNSORTED_STREAM)
        previous = note.note_id
        yield note


# Pravidla porovnávají nezávislé proudy, karanténu, běhy a nastavení obnovy značek.
def _binding_rules(  # ruff: ignore[too-many-arguments]
    planned: PlannedNote | None,
    english: InputNote | None,
    czech: InputNote | None,
    *,
    quarantined: bool,
    known_runs: frozenset[datetime],
    masking: Masking,
) -> Counter[str]:
    reasons: Counter[str] = Counter()
    reasons[COHORT_OUTSIDE_PLAN] += english is not None and planned is None
    reasons[PLAN_OUTSIDE_COHORT] += planned is not None and english is None
    reasons[CORPUS_OUTSIDE_PLAN] += czech is not None and planned is None
    reasons[WRONG_ENGLISH_LANGUAGE] += (
        english is not None and english.language != Language.EN
    )
    reasons[WRONG_CZECH_LANGUAGE] += czech is not None and czech.language != Language.CS
    if planned is None:
        return reasons
    reasons[SOURCE_CHANGED] += (
        english is not None and text_sha256(english.text) != planned.source_sha256
    )
    reasons[QUARANTINED_IN_CORPUS] += quarantined and czech is not None
    reasons[MISSING_TRANSLATION] += not quarantined and czech is None
    reasons[UNKNOWN_OUTPUT_RUN] += any(
        part.run not in known_runs for part in planned.parts
    )
    if czech is not None:
        reasons[TRANSLATION_CHANGED] += czech.text != joined_translation(
            tuple(part.text for part in planned.parts), masking
        )
        # Stejné note_id už v InputNote vynucuje stejného pacienta, porovnáváme jen labely.
        reasons[LABELS_CHANGED] += (
            english is not None and czech.labels != english.labels
        )
    return reasons


# Nezávislé vstupy jednoho průchodu nelze sloučit bez ztráty jejich doménových hranic.
def corpus_summary(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
    planned: Iterable[PlannedNote],
    english: Iterable[InputNote],
    czech: Iterable[InputNote],
    quarantine: Mapping[str, Mapping[str, Sequence[str]]],
    known_runs: frozenset[datetime],
    usage: TranslationUsage,
    masking: Masking,
) -> TranslationCorpusSummary:
    """Ověří tři seřazené proudy a spočítá agregáty v jediném průchodu.

    Returns:
        Agregáty úplného korpusu bez zpráv z karantény.

    Raises:
        InvalidInputError: Porušení vazby nebo pořadí; hláška nese jen pravidla a počty.
    """
    plans, originals, translations = (
        iter(_ordered(planned)),
        iter(_ordered(english)),
        iter(_ordered(czech)),
    )
    next_planned, next_english, next_czech = (
        next(plans, None),
        next(originals, None),
        next(translations, None),
    )
    remaining_quarantine = set(quarantine)
    reasons: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    by_defect: Counter[str] = Counter()
    while (
        next_planned is not None or next_english is not None or next_czech is not None
    ):
        current = min(
            note.note_id
            for note in (next_planned, next_english, next_czech)
            if note is not None
        )
        plan = (
            next_planned
            if next_planned is not None and next_planned.note_id == current
            else None
        )
        original = (
            next_english
            if next_english is not None and next_english.note_id == current
            else None
        )
        translation = (
            next_czech
            if next_czech is not None and next_czech.note_id == current
            else None
        )
        reasons.update(
            _binding_rules(
                plan,
                original,
                translation,
                quarantined=current in quarantine,
                known_runs=known_runs,
                masking=masking,
            )
        )
        counts["translated"] += translation is not None
        if plan is not None:
            counts["notes"] += 1
            counts["quarantined"] += current in quarantine
            remaining_quarantine.discard(current)
            by_defect.update(quarantine.get(current, {}).keys())
            if translation is not None:
                counts["parts"] += len(plan.parts)
                counts["mismatches"] += sum(
                    deid_markers(restored_markers(part.text)) != part.markers
                    for part in plan.parts
                )
        if plan is not None:
            next_planned = next(plans, None)
        if original is not None:
            next_english = next(originals, None)
        if translation is not None:
            next_czech = next(translations, None)
    reasons[QUARANTINE_OUTSIDE_PLAN] += len(remaining_quarantine)
    reasons[EMPTY_CORPUS] += counts["translated"] == 0
    reasons[EMPTY_PLAN] += counts["notes"] == 0
    if any(reasons.values()):
        msg = "; ".join(f"{rule}: {count}" for rule, count in reasons.items() if count)
        raise InvalidInputError(msg)
    return TranslationCorpusSummary(
        **usage.model_dump(),
        notes=counts["notes"],
        translated_notes=counts["translated"],
        quarantined_notes=counts["quarantined"],
        quarantine_rate=counts["quarantined"] / counts["notes"],
        quarantined_by_defect=dict(by_defect),
        corpus_parts=counts["parts"],
        marker_mismatch_parts=counts["mismatches"],
        marker_mismatch_rate=counts["mismatches"] / counts["parts"],
    )
