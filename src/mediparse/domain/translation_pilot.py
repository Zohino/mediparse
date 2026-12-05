"""Měření pilotu překladu a invarianty srovnání variant."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
)

from mediparse.domain.costs import nearest_rank
from mediparse.domain.digest import CommitSha, Sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_plan import Decoding, Filling, Masking
from mediparse.domain.translation_run import TranslationBatch, TranslationRunLine

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


DefectKind = Literal["marker", "number"]
DefectContext = Literal[
    "lab",
    "adjacent",
    "temperature",
    "weight",
    "time",
    "list_index",
    "small_integer",
    "mixed",
    "other",
]
DefectOutcome = Literal[
    "kept",
    "malformed",
    "renumbered",
    "reformatted",
    "converted",
    "converted_inexact",
    "quarantined",
    "short_part",
    "dropped",
]


class DefectCount(BaseModel):
    """Počet tokenů jedné kategorie bez zdrojového či cílového textu."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    kind: DefectKind
    context: DefectContext
    outcome: DefectOutcome
    tokens: PositiveInt


class TranslationDefectRow(BaseModel):
    """Agregát vad; workdir je pořadí argumentu CLI i index requests_sha256.

    Stejný index určuje řádek hlavní tabulky pilotu.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    workdir: NonNegativeInt
    kind: DefectKind
    context: DefectContext
    outcome: DefectOutcome
    tokens: PositiveInt
    notes: PositiveInt


class NoteTranslation(BaseModel):
    """Měření a identita přeložené zprávy bez jejího textu."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    note_id: str
    source_sha256: Sha256
    parts: PositiveInt
    source_chars: PositiveInt
    target_chars: NonNegativeInt
    source_content_chars: PositiveInt
    target_content_chars: NonNegativeInt
    source_digits: NonNegativeInt
    target_digits: NonNegativeInt
    truncated_parts: NonNegativeInt
    empty_parts: NonNegativeInt
    untranslated_parts: NonNegativeInt
    missing_markers: NonNegativeInt
    extra_markers: NonNegativeInt
    duplicated_markers: NonNegativeInt
    marker_mismatch_parts: NonNegativeInt
    part_content_ratios: tuple[NonNegativeFloat, ...]
    content_outlier_parts: NonNegativeInt
    defects: tuple[DefectCount, ...]

    @property
    def content_ratio(self) -> float:
        """Poměr délky překladu a zdroje bez bílých znaků."""
        return self.target_content_chars / self.source_content_chars

    @property
    def marker_problems(self) -> bool:
        """Zda chybí, přebývají nebo jsou zdvojené značky."""
        return bool(
            self.missing_markers or self.extra_markers or self.duplicated_markers
        )

    @property
    def flagged(self) -> bool:
        """Zda sběr hlásí vadu části, značek nebo vybočující poměr obsahu."""
        return bool(
            self.truncated_parts
            or self.empty_parts
            or self.untranslated_parts
            or self.marker_problems
            or self.marker_mismatch_parts
            or self.content_outlier_parts
        )


class PilotWorkdir(BaseModel):
    """Vstupy a měření jednoho pracovního adresáře pilotu."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    requests_sha256: Sha256
    outputs_sha256: Sha256
    model: str
    revision: CommitSha
    dtype: str
    decoding: Decoding
    masking: Masking
    window: PositiveInt
    max_model_len: PositiveInt
    mid_section_parts: NonNegativeInt
    unique_requests: NonNegativeInt
    notes: tuple[NoteTranslation, ...]
    runs: tuple[TranslationRunLine, ...]
    batches: tuple[TranslationBatch, ...]

    @property
    def setup(self) -> tuple[str, str, str, Decoding, Masking]:
        """Nastavení překladu, které musí srovnávané plány sdílet."""
        return self.model, self.revision, self.dtype, self.decoding, self.masking

    @property
    def sources(self) -> frozenset[tuple[str, str]]:
        """Množina zdrojových zpráv s otisky pro srovnání různých plánů."""
        return frozenset((note.note_id, note.source_sha256) for note in self.notes)


class TranslationPilotRow(BaseModel):
    """Veřejné agregáty jednoho adresáře pilotu v pořadí sloupců tabulky.

    prompt_tokens a output_tokens počítají tokeny promptů poslaných modelu
    po deduplikaci identických klíčů; parts a počty vadných částí
    (truncated_parts, empty_parts, untranslated_parts, marker_mismatch_parts,
    content_outlier_parts)
    počítají části plánu.
    """

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    batch: int
    filling: Filling
    gpu: str
    window: int
    max_model_len: int
    notes: int
    parts: int
    mid_section_parts: int
    prompt_tokens: int
    output_tokens: int
    truncated_parts: int
    empty_parts: int
    untranslated_parts: int
    notes_truncated: int
    notes_untranslated: int
    notes_marker_problems: int
    missing_markers: int
    extra_markers: int
    duplicated_markers: int
    marker_mismatch_parts: int
    notes_marker_mismatch: int
    content_outlier_parts: int
    notes_content_outlier: int
    notes_flagged: int
    length_ratio_p5: float
    length_ratio_p50: float
    length_ratio_p95: float
    content_ratio_p5: float
    content_ratio_p50: float
    content_ratio_p95: float
    parts_content_checked: int
    part_content_ratio_min: float | None
    part_content_ratio_p1: float | None
    part_content_ratio_p50: float | None
    part_content_ratio_p99: float | None
    part_content_ratio_max: float | None
    content_shift_p1: float
    content_shift_p5: float
    content_shift_p50: float
    content_shift_p95: float
    content_shift_p99: float
    digits_delta_p1: int
    digits_delta_p5: int
    digits_delta_p50: int
    notes_digits_lost: int
    notes_digits_below_first: int
    load_seconds: float
    translate_seconds: float
    memory_used_gb: float
    kv_cache_tokens: int | None
    kv_cache_max_concurrency: float | None
    max_num_seqs: int
    max_num_batched_tokens: int
    parts_per_note_p50: int
    parts_per_note_p95: int
    parts_per_note_max: int


def defect_rows(workdirs: Sequence[PilotWorkdir]) -> tuple[TranslationDefectRow, ...]:
    """Sečte tokeny a zprávy každé kategorie podle pořadí adresářů.

    Returns:
        Nenulové agregáty seřazené podle adresáře, druhu, kontextu a výsledku.

    Raises:
        InvalidInputError: Diagnostika neodpovídá počtu chybějících značek.
    """
    rows = []
    for index, workdir in enumerate(workdirs):
        tokens: Counter[tuple[DefectKind, DefectContext, DefectOutcome]] = Counter()
        notes: Counter[tuple[DefectKind, DefectContext, DefectOutcome]] = Counter()
        for note in workdir.notes:
            if (
                sum(
                    defect.tokens
                    for defect in note.defects
                    if defect.kind == "marker" and defect.outcome != "kept"
                )
                != note.missing_markers
            ):
                msg = "Počet chybějících značek neodpovídá diagnostice zprávy."
                raise InvalidInputError(msg)
            categories = set()
            for defect in note.defects:
                key = (defect.kind, defect.context, defect.outcome)
                tokens[key] += defect.tokens
                categories.add(key)
            notes.update(categories)
        rows.extend(
            TranslationDefectRow(
                workdir=index,
                kind=kind,
                context=context,
                outcome=outcome,
                tokens=count,
                notes=notes[kind, context, outcome],
            )
            for (kind, context, outcome), count in sorted(tokens.items())
        )
    return tuple(rows)


def pilot_rows(workdirs: Sequence[PilotWorkdir]) -> tuple[TranslationPilotRow, ...]:
    """Ověří porovnatelnost a úplnost pilotu a sečte měření adresářů.

    Posun obsahu a notes_digits_below_first se počítají proti téže zprávě
    prvního adresáře.

    Returns:
        Jeden veřejný řádek na adresář ve vstupním pořadí.

    Raises:
        InvalidInputError: Pilot je prázdný, neúplný, běhy nejsou porovnatelné
            nebo adresář obsahuje duplicitní zprávu.
    """
    if (
        not workdirs
        or len({workdir.setup for workdir in workdirs}) != 1
        or len({workdir.sources for workdir in workdirs}) != 1
    ):
        msg = "Pilot musí obsahovat porovnatelné plány nad stejnými zdroji zpráv."
        raise InvalidInputError(msg)
    if len({run.gpu for workdir in workdirs for run in workdir.runs}) > 1:
        msg = "Všechny běhy pilotu musí používat stejnou kartu GPU."
        raise InvalidInputError(msg)
    for workdir in workdirs:
        _ensure_complete(workdir)
    baseline_notes = {note.note_id: note for note in workdirs[0].notes}
    return tuple(_pilot_row(workdir, baseline_notes) for workdir in workdirs)


def _ensure_complete(workdir: PilotWorkdir) -> None:
    if not workdir.notes or not workdir.runs:
        msg = "Adresář pilotu musí obsahovat požadavky i běhy."
        raise InvalidInputError(msg)
    if len({note.note_id for note in workdir.notes}) != len(workdir.notes):
        msg = "Zprávy adresáře pilotu musí mít jedinečné identifikátory."
        raise InvalidInputError(msg)
    if any(run.requests_sha256 != workdir.requests_sha256 for run in workdir.runs):
        msg = "Otisk požadavků běhu neodpovídá adresáři pilotu."
        raise InvalidInputError(msg)
    if len({(run.batch, run.filling) for run in workdir.runs}) != 1:
        msg = "Běhy jednoho adresáře musí mít stejnou velikost dávky i plnění."
        raise InvalidInputError(msg)
    starts = {run.started for run in workdir.runs}
    if any(batch.run not in starts for batch in workdir.batches):
        msg = "Dávka odkazuje na neznámý běh pilotu."
        raise InvalidInputError(msg)
    if sum(batch.requests for batch in workdir.batches) != workdir.unique_requests:
        msg = "Počet požadavků dávek neodpovídá úplnému plánu pilotu."
        raise InvalidInputError(msg)


def _pilot_row(
    workdir: PilotWorkdir, baseline_notes: Mapping[str, NoteTranslation]
) -> TranslationPilotRow:
    parts_per_note = [note.parts for note in workdir.notes]
    ratios = [note.target_chars / note.source_chars for note in workdir.notes]
    content_ratios = [note.content_ratio for note in workdir.notes]
    part_content_ratios = [
        ratio for note in workdir.notes for ratio in note.part_content_ratios
    ]
    content_shifts = [
        note.content_ratio - baseline_notes[note.note_id].content_ratio
        for note in workdir.notes
    ]
    digits_deltas = [note.target_digits - note.source_digits for note in workdir.notes]
    last = max(workdir.runs, key=lambda run: run.started)
    return TranslationPilotRow(
        batch=last.batch,
        filling=last.filling,
        gpu=last.gpu,
        window=workdir.window,
        max_model_len=workdir.max_model_len,
        mid_section_parts=workdir.mid_section_parts,
        notes=len(parts_per_note),
        parts=sum(parts_per_note),
        prompt_tokens=sum(batch.prompt_tokens for batch in workdir.batches),
        output_tokens=sum(batch.output_tokens for batch in workdir.batches),
        truncated_parts=sum(note.truncated_parts for note in workdir.notes),
        empty_parts=sum(note.empty_parts for note in workdir.notes),
        untranslated_parts=sum(note.untranslated_parts for note in workdir.notes),
        notes_truncated=sum(bool(note.truncated_parts) for note in workdir.notes),
        notes_untranslated=sum(bool(note.untranslated_parts) for note in workdir.notes),
        notes_marker_problems=sum(note.marker_problems for note in workdir.notes),
        missing_markers=sum(note.missing_markers for note in workdir.notes),
        extra_markers=sum(note.extra_markers for note in workdir.notes),
        duplicated_markers=sum(note.duplicated_markers for note in workdir.notes),
        marker_mismatch_parts=sum(note.marker_mismatch_parts for note in workdir.notes),
        notes_marker_mismatch=sum(
            bool(note.marker_mismatch_parts) for note in workdir.notes
        ),
        content_outlier_parts=sum(note.content_outlier_parts for note in workdir.notes),
        notes_content_outlier=sum(
            bool(note.content_outlier_parts) for note in workdir.notes
        ),
        notes_flagged=sum(note.flagged for note in workdir.notes),
        length_ratio_p5=nearest_rank(ratios, 5),
        length_ratio_p50=nearest_rank(ratios, 50),
        length_ratio_p95=nearest_rank(ratios, 95),
        content_ratio_p5=nearest_rank(content_ratios, 5),
        content_ratio_p50=nearest_rank(content_ratios, 50),
        content_ratio_p95=nearest_rank(content_ratios, 95),
        parts_content_checked=len(part_content_ratios),
        part_content_ratio_min=min(part_content_ratios, default=None),
        part_content_ratio_p1=_rank_or_none(part_content_ratios, 1),
        part_content_ratio_p50=_rank_or_none(part_content_ratios, 50),
        part_content_ratio_p99=_rank_or_none(part_content_ratios, 99),
        part_content_ratio_max=max(part_content_ratios, default=None),
        content_shift_p1=nearest_rank(content_shifts, 1),
        content_shift_p5=nearest_rank(content_shifts, 5),
        content_shift_p50=nearest_rank(content_shifts, 50),
        content_shift_p95=nearest_rank(content_shifts, 95),
        content_shift_p99=nearest_rank(content_shifts, 99),
        digits_delta_p1=int(nearest_rank(digits_deltas, 1)),
        digits_delta_p5=int(nearest_rank(digits_deltas, 5)),
        digits_delta_p50=int(nearest_rank(digits_deltas, 50)),
        notes_digits_lost=sum(delta < 0 for delta in digits_deltas),
        notes_digits_below_first=sum(
            note.target_digits < baseline_notes[note.note_id].target_digits
            for note in workdir.notes
        ),
        load_seconds=sum(run.loaded_seconds for run in workdir.runs),
        translate_seconds=sum(batch.seconds for batch in workdir.batches),
        memory_used_gb=last.memory_used_gb,
        kv_cache_tokens=last.kv_cache_tokens,
        kv_cache_max_concurrency=last.kv_cache_max_concurrency,
        max_num_seqs=last.max_num_seqs,
        max_num_batched_tokens=last.max_num_batched_tokens,
        parts_per_note_p50=int(nearest_rank(parts_per_note, 50)),
        parts_per_note_p95=int(nearest_rank(parts_per_note, 95)),
        parts_per_note_max=max(parts_per_note),
    )


def _rank_or_none(values: Sequence[float], percent: int) -> float | None:
    return nearest_rank(values, percent) if values else None
