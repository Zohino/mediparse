"""Ruční orákula agregace pilotu a odmítnutí neporovnatelných běhů."""

from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_pilot import (
    DefectCount,
    NoteTranslation,
    PilotWorkdir,
    TranslationPilotRow,
    defect_rows,
    pilot_rows,
)
from mediparse.domain.translation_plan import Decoding
from mediparse.domain.translation_run import TranslationBatch, TranslationRunLine
from tests.support import plan_header
from tests.workdir_support import (
    FIRST_START,
    LAST_START,
    REVISION,
)


def _note(note_id: str, parts: int = 1, **changes: object) -> NoteTranslation:
    return NoteTranslation.model_validate(
        {
            "note_id": note_id,
            "source_sha256": "1" * 64,
            "parts": parts,
            "source_chars": 100,
            "target_chars": 100,
            "source_content_chars": 100,
            "target_content_chars": 100,
            "source_digits": 0,
            "target_digits": 0,
            "truncated_parts": 0,
            "empty_parts": 0,
            "untranslated_parts": 0,
            "missing_markers": 0,
            "extra_markers": 0,
            "duplicated_markers": 0,
            "marker_mismatch_parts": 0,
            "part_content_ratios": (),
            "content_outlier_parts": 0,
            "defects": (),
        }
        | changes
    )


def _complete(
    workdir: PilotWorkdir, notes: tuple[NoteTranslation, ...], **changes: object
) -> PilotWorkdir:
    """Sestaví úplný testovací plán, jehož části mají různé klíče.

    Returns:
        Adresář s počtem promptů a dávkou odpovídajícími částem zpráv.
    """
    parts = sum(note.parts for note in notes)
    return workdir.model_copy(
        update={
            "notes": notes,
            "unique_requests": parts,
            "batches": (workdir.batches[0].model_copy(update={"requests": parts}),),
            **changes,
        }
    )


@pytest.fixture
def workdir() -> PilotWorkdir:
    """Šest částí tří zpráv s ručně spočítanými tokeny a časy.

    Returns:
        Vstup bez souborů a I/O.
    """
    started = datetime.fromisoformat(LAST_START)
    return PilotWorkdir(
        requests_sha256="a" * 64,
        setup=plan_header(
            model="model", revision=REVISION, window=2048, max_model_len=2048
        ),
        outputs_sha256="e" * 64,
        mid_section_parts=1,
        unique_requests=6,
        notes=(_note("a"), _note("b", 3), _note("c", 2)),
        runs=(
            TranslationRunLine(
                started=started,
                requests_sha256="a" * 64,
                script_sha256="5" * 64,
                gpu="NVIDIA RTX PRO 6000",
                capability="12.0",
                cuda="13.0",
                packages={"vllm": "0.30.0"},
                batch=4,
                filling="fixed",
                loaded_seconds=300.0,
                memory_used_gb=85.2,
                kv_cache_tokens=120000,
                kv_cache_max_concurrency=58.6,
                max_num_seqs=1024,
                max_num_batched_tokens=16384,
            ),
        ),
        batches=(
            TranslationBatch(
                run=started,
                requests=4,
                seconds=10.0,
                prompt_tokens=400,
                output_tokens=700,
                truncated=0,
            ),
            TranslationBatch(
                run=started,
                requests=2,
                seconds=5.5,
                prompt_tokens=150,
                output_tokens=260,
                truncated=1,
            ),
        ),
    )


def test_pilot_rows_match_hand_computation(workdir: PilotWorkdir) -> None:
    """Pořadí nad [1, 2, 3] dává p50=2, p95=3; tokeny a časy se sčítají."""
    assert pilot_rows([workdir]) == (
        TranslationPilotRow(
            batch=4,
            filling="fixed",
            gpu="NVIDIA RTX PRO 6000",
            window=2048,
            max_model_len=2048,
            mid_section_parts=1,
            empty_parts=0,
            untranslated_parts=0,
            notes_untranslated=0,
            notes_truncated=0,
            notes_marker_problems=0,
            missing_markers=0,
            extra_markers=0,
            duplicated_markers=0,
            marker_mismatch_parts=0,
            notes_marker_mismatch=0,
            content_outlier_parts=0,
            notes_content_outlier=0,
            notes_flagged=0,
            length_ratio_p5=1.0,
            length_ratio_p50=1.0,
            length_ratio_p95=1.0,
            content_ratio_p5=1.0,
            content_ratio_p50=1.0,
            content_ratio_p95=1.0,
            parts_content_checked=0,
            part_content_ratio_min=None,
            part_content_ratio_p1=None,
            part_content_ratio_p50=None,
            part_content_ratio_p99=None,
            part_content_ratio_max=None,
            content_shift_p1=0.0,
            content_shift_p5=0.0,
            content_shift_p50=0.0,
            content_shift_p95=0.0,
            content_shift_p99=0.0,
            digits_delta_p1=0,
            digits_delta_p5=0,
            digits_delta_p50=0,
            notes_digits_lost=0,
            notes_digits_below_first=0,
            notes=3,
            parts=6,
            prompt_tokens=550,
            output_tokens=960,
            truncated_parts=0,
            load_seconds=300.0,
            translate_seconds=15.5,
            memory_used_gb=85.2,
            kv_cache_tokens=120000,
            kv_cache_max_concurrency=58.6,
            max_num_seqs=1024,
            max_num_batched_tokens=16384,
            parts_per_note_p50=2,
            parts_per_note_p95=3,
            parts_per_note_max=3,
        ),
    )


def test_pilot_rows_count_parts_per_note(workdir: PilotWorkdir) -> None:
    """Pořadí nad [1, 2] dává p50=1 a p95=2."""
    changed = _complete(workdir, (_note("n1", 2), _note("n2")))
    (row,) = pilot_rows([changed])
    assert (
        row.notes,
        row.parts,
        row.parts_per_note_p50,
        row.parts_per_note_p95,
        row.parts_per_note_max,
    ) == (2, 3, 1, 2, 2)


def test_pilot_rows_p95_at_rank_boundary(workdir: PilotWorkdir) -> None:
    """Devatenáct jedniček a dvojka mají p95 na 19. hodnotě, tedy jedna."""
    changed = _complete(
        workdir,
        (*tuple(_note(f"n{index}") for index in range(19)), _note("last", 2)),
    )
    (row,) = pilot_rows([changed])
    assert row.parts_per_note_p95 == 1
    assert row.parts_per_note_max == 2


def test_pilot_rows_take_memory_from_last_resumed_run(workdir: PilotWorkdir) -> None:
    """Čas načtení se sčítá, paměť a cache patří chronologicky poslednímu běhu."""
    early = workdir.runs[0].model_copy(
        update={
            "started": datetime.fromisoformat(FIRST_START),
            "gpu": "NVIDIA H100",
            "batch": 25,
            "memory_used_gb": 80.0,
            "kv_cache_tokens": 100000,
            "kv_cache_max_concurrency": 48.8,
        }
    )
    late = workdir.runs[0].model_copy(
        update={"gpu": "NVIDIA H100", "batch": 25, "loaded_seconds": 40.0}
    )
    (row,) = pilot_rows([workdir.model_copy(update={"runs": (late, early)})])
    assert (
        row.load_seconds,
        row.memory_used_gb,
        row.kv_cache_tokens,
        row.kv_cache_max_concurrency,
    ) == (340.0, 85.2, 120000, 58.6)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("empty", "porovnatelné"),
        ("source_hash", "porovnatelné"),
        ("note_set", "porovnatelné"),
        ("model", "porovnatelné"),
        ("dtype", "porovnatelné"),
        ("revision", "porovnatelné"),
        ("decoding", "porovnatelné"),
        ("no_requests", "požadavky i běhy"),
        ("no_runs", "požadavky i běhy"),
        ("run_hash", "Otisk požadavků běhu"),
        ("batches", "stejnou velikost dávky i plnění"),
        ("filling", "stejnou velikost dávky i plnění"),
        ("gpus", "stejnou kartu GPU"),
        ("unknown_run", "neznámý běh dávky"),
        ("incomplete", "Počet požadavků dávek"),
        ("duplicate_note", "jedinečné"),
    ],
)
def test_pilot_rows_refuse_inconsistent_input(
    workdir: PilotWorkdir, case: str, message: str
) -> None:
    """Neúplný nebo neporovnatelný pilot se nesmí zveřejnit."""
    run = workdir.runs[0]
    changes = {
        "source_hash": {
            "notes": (_note("a", source_sha256="2" * 64), _note("b", 3), _note("c", 2))
        },
        "duplicate_note": {
            "notes": (
                _note("different"),
                _note("different"),
                _note("b", 3),
                _note("c", 2),
            )
        },
        "note_set": {"notes": (_note("different"), _note("b", 3), _note("c", 2))},
        "model": {"setup": workdir.setup.model_copy(update={"model": "other"})},
        "dtype": {"setup": workdir.setup.model_copy(update={"dtype": "float16"})},
        "revision": {"setup": workdir.setup.model_copy(update={"revision": "f" * 40})},
        "decoding": {
            "setup": workdir.setup.model_copy(
                update={"decoding": Decoding(temperature=0.5, stop_token_ids=(1, 106))}
            )
        },
        "no_requests": {"notes": (), "batches": ()},
        "no_runs": {"runs": ()},
        "run_hash": {"runs": (run.model_copy(update={"requests_sha256": "b" * 64}),)},
        "filling": {"runs": (run, run.model_copy(update={"filling": "continuous"}))},
        "batches": {
            "runs": (
                run.model_copy(update={"batch": 25}),
                run.model_copy(update={"batch": 256}),
            )
        },
        "gpus": {
            "runs": (run.model_copy(update={"batch": 256, "gpu": "NVIDIA H100"}),)
        },
        "unknown_run": {
            "batches": (
                workdir.batches[0].model_copy(
                    update={"run": run.started.replace(year=2025)}
                ),
                workdir.batches[1],
            )
        },
        "incomplete": {
            "batches": (
                workdir.batches[0].model_copy(update={"requests": 3}),
                workdir.batches[1],
            )
        },
    }
    workdirs = [] if case == "empty" else [workdir.model_copy(update=changes[case])]
    if case in {
        "source_hash",
        "note_set",
        "revision",
        "decoding",
        "gpus",
        "model",
        "dtype",
    }:
        workdirs.insert(
            0,
            workdir.model_copy(
                update={"runs": (run.model_copy(update={"batch": 25}),)}
            ),
        )
    with pytest.raises(InvalidInputError, match=message) as error:
        pilot_rows(workdirs)
    assert "different" not in str(error.value)


def test_pilot_rows_quality_match_hand_computation(workdir: PilotWorkdir) -> None:
    """Poměry 0,5; 0,8; 1,0; 1,2 mají nejbližší pořadí 1, 2 a 4."""
    changed = _complete(
        workdir,
        (
            _note("A", target_chars=120, truncated_parts=1),
            _note("B", source_chars=200, target_chars=100, empty_parts=1),
            _note("C", extra_markers=1),
            _note("D", target_chars=80),
        ),
        setup=workdir.setup.model_copy(update={"max_model_len": 6554}),
    )
    (row,) = pilot_rows((changed,))
    assert (
        row.notes_flagged,
        row.notes_truncated,
        row.notes_marker_problems,
        row.empty_parts,
        row.extra_markers,
        row.missing_markers,
    ) == (3, 1, 1, 1, 1, 0)
    assert (row.length_ratio_p5, row.length_ratio_p50, row.length_ratio_p95) == (
        0.5,
        0.8,
        1.2,
    )
    assert (row.window, row.max_model_len, row.mid_section_parts) == (2048, 6554, 1)


def test_pilot_rows_accept_different_requests_with_same_notes(
    workdir: PilotWorkdir,
) -> None:
    """Jiné plány nad stejnými zdroji jsou porovnatelné."""
    other = workdir.model_copy(
        update={
            "requests_sha256": "b" * 64,
            "runs": (workdir.runs[0].model_copy(update={"requests_sha256": "b" * 64}),),
        }
    )
    assert len(pilot_rows((workdir, other))) == 2


def test_pilot_rows_length_ratios_at_rank_boundaries(workdir: PilotWorkdir) -> None:
    """Nad 20 poměry leží p5 na 1. a p95 na 19. hodnotě."""
    changed = _complete(
        workdir,
        tuple(_note(f"n{value}", target_chars=value) for value in range(1, 21)),
    )
    (row,) = pilot_rows((changed,))
    assert (row.length_ratio_p5, row.length_ratio_p95) == (0.01, 0.19)


def test_pilot_rows_content_ratios_and_shifts_match_hand_computation(
    workdir: PilotWorkdir,
) -> None:
    """Párování podle identity zachová ruční rozdíly i při jiném pořadí zpráv."""

    def notes(targets: dict[str, tuple[int, int]]) -> tuple[NoteTranslation, ...]:
        measured = []
        for note_id, (content_chars, digits) in targets.items():
            source_chars = 200 if note_id == "C" else 100
            measured.append(
                _note(
                    note_id,
                    source_chars=source_chars,
                    source_content_chars=source_chars,
                    target_content_chars=content_chars,
                    source_digits=7,
                    target_digits=digits,
                )
            )
        return tuple(measured)

    first = _complete(
        workdir,
        notes({"A": (110, 7), "B": (120, 7), "C": (220, 7), "D": (100, 7)}),
    )
    second = first.model_copy(
        update={
            "notes": notes({"B": (120, 7), "A": (90, 5), "D": (95, 6), "C": (240, 8)}),
        }
    )
    baseline, row = pilot_rows((first, second))
    assert baseline.notes_digits_below_first == 0
    assert row.notes_digits_below_first == 2
    assert (
        baseline.content_ratio_p5,
        baseline.content_ratio_p50,
        baseline.content_ratio_p95,
    ) == pytest.approx((1.0, 1.1, 1.2))
    assert (
        baseline.content_shift_p1,
        baseline.content_shift_p5,
        baseline.content_shift_p50,
        baseline.content_shift_p95,
        baseline.content_shift_p99,
    ) == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert (
        baseline.digits_delta_p1,
        baseline.digits_delta_p5,
        baseline.digits_delta_p50,
        baseline.notes_digits_lost,
    ) == (0, 0, 0, 0)
    assert (
        row.content_ratio_p5,
        row.content_ratio_p50,
        row.content_ratio_p95,
    ) == pytest.approx((0.9, 0.95, 1.2))
    assert (
        row.content_shift_p1,
        row.content_shift_p5,
        row.content_shift_p50,
        row.content_shift_p95,
        row.content_shift_p99,
    ) == pytest.approx((-0.2, -0.2, -0.05, 0.1, 0.1))
    assert (
        row.digits_delta_p1,
        row.digits_delta_p5,
        row.digits_delta_p50,
        row.notes_digits_lost,
    ) == (-2, -2, -1, 2)


def test_pilot_rows_content_shifts_at_rank_boundaries(workdir: PilotWorkdir) -> None:
    """Sto zpráv dává percentilu p pořadí p včetně krajních posunů a číslic."""
    first = _complete(workdir, tuple(_note(f"n{value}") for value in range(1, 101)))
    second = first.model_copy(
        update={
            "notes": tuple(
                _note(
                    f"n{value}",
                    target_content_chars=value,
                    source_digits=100,
                    target_digits=value,
                )
                for value in range(1, 101)
            ),
        }
    )
    _, row = pilot_rows((first, second))
    assert (
        row.content_shift_p1,
        row.content_shift_p5,
        row.content_shift_p50,
        row.content_shift_p95,
        row.content_shift_p99,
    ) == pytest.approx((-0.99, -0.95, -0.50, -0.05, -0.01))
    assert (
        row.content_ratio_p5,
        row.content_ratio_p50,
        row.content_ratio_p95,
    ) == pytest.approx((0.05, 0.50, 0.95))
    assert (row.digits_delta_p1, row.digits_delta_p5, row.digits_delta_p50) == (
        -99,
        -95,
        -50,
    )
    assert row.notes_digits_lost == 99


def test_note_translation_refuses_zero_source_content() -> None:
    """Poměr obsahu vyžaduje nenulový počet znaků zdroje."""
    with pytest.raises(ValidationError, match="source_content_chars"):
        _note("a", source_content_chars=0)


def test_complete_plan_counts_distinct_keys(workdir: PilotWorkdir) -> None:
    """Tři části se dvěma klíči potřebují dva prompty, nikoli tři."""
    changed = workdir.model_copy(
        update={
            "notes": (_note("n1", 2), _note("n2")),
            "unique_requests": 2,
            "batches": (workdir.batches[0].model_copy(update={"requests": 2}),),
        }
    )
    (row,) = pilot_rows((changed,))
    assert row.parts == 3
    with pytest.raises(
        InvalidInputError,
        match=r"^Počet požadavků dávek neodpovídá úplnému plánu pilotu\.$",
    ):
        pilot_rows((changed.model_copy(update={"unique_requests": 3}),))


def test_shared_truncated_output_counts_each_part(workdir: PilotWorkdir) -> None:
    """Jediný uříznutý prompt dává dvě uříznuté části dvou zpráv."""
    shared = workdir.model_copy(
        update={
            "notes": (_note("n1", truncated_parts=1), _note("n2", truncated_parts=1)),
            "unique_requests": 1,
            "batches": (
                workdir.batches[0].model_copy(update={"requests": 1, "truncated": 1}),
            ),
        }
    )
    (row,) = pilot_rows((shared,))
    assert row.truncated_parts == 2
    assert row.notes_truncated == 2
    assert (row.prompt_tokens, row.output_tokens) == (400, 700)


def test_empty_plan_is_refused_by_domain(workdir: PilotWorkdir) -> None:
    """Prázdný plán projde schématem a doména ho odmítne jako neúplný."""
    empty = PilotWorkdir.model_validate({
        **workdir.model_dump(),
        "notes": (),
        "batches": (),
        "unique_requests": 0,
    })
    with pytest.raises(InvalidInputError, match="požadavky i běhy"):
        pilot_rows((empty,))


def test_row_counts_untranslated_parts_and_notes(workdir: PilotWorkdir) -> None:
    """Tři anglické části ve dvou zprávách označí právě dvě zprávy."""
    changed = _complete(
        workdir,
        (
            _note("A", untranslated_parts=2),
            _note("B", untranslated_parts=1),
            _note("C"),
        ),
    )
    (row,) = pilot_rows((changed,))
    assert row.untranslated_parts == 3
    assert row.notes_untranslated == 2
    assert row.notes_flagged == 2


def test_row_counts_marker_mismatched_parts_and_notes(workdir: PilotWorkdir) -> None:
    """Dvě, nula a jedna vadná část dávají tři části a dvě označené zprávy."""
    notes = tuple(
        _note(name, parts=2, marker_mismatch_parts=count)
        for name, count in zip(("a", "b", "c"), (2, 0, 1), strict=True)
    )
    (row,) = pilot_rows((_complete(workdir, notes),))
    assert row.marker_mismatch_parts == 3
    assert row.notes_marker_mismatch == 2
    assert row.notes_flagged == 2


def test_row_counts_content_outlier_parts_and_notes(workdir: PilotWorkdir) -> None:
    """Tři poměry mají medián 1,1 a jedna ze tří zpráv vybočuje."""
    notes = (
        _note("A", 2, part_content_ratios=(0.7, 1.1), content_outlier_parts=1),
        _note("B", part_content_ratios=(1.2,)),
        _note("C"),
    )
    (row,) = pilot_rows([_complete(workdir, notes)])
    assert row.parts_content_checked == 3
    assert row.content_outlier_parts == 1
    assert row.notes_content_outlier == 1
    assert row.part_content_ratio_p50 == pytest.approx(1.1)
    assert row.notes_flagged == 1
    assert [note.flagged for note in notes] == [True, False, False]


def test_row_content_ratio_quantiles_are_distinct_ranks(workdir: PilotWorkdir) -> None:
    """Dvě stě neseřazených hodnot rozliší ranky 1, 2, 100, 198 a 200."""
    (row,) = pilot_rows([
        _complete(
            workdir,
            (
                _note(
                    "A",
                    200,
                    part_content_ratios=tuple(k / 100 for k in range(200, 0, -1)),
                ),
            ),
        )
    ])
    assert (
        row.part_content_ratio_min,
        row.part_content_ratio_p1,
        row.part_content_ratio_p50,
        row.part_content_ratio_p99,
        row.part_content_ratio_max,
    ) == (0.01, 0.02, 1.0, 1.98, 2.0)


def test_defect_rows_sum_tokens_and_count_notes(workdir: PilotWorkdir) -> None:
    """Součet tokenů a počet zpráv se počítají zvlášť, řazení je stabilní."""
    number = DefectCount(kind="number", context="lab", outcome="kept", tokens=4)
    other = DefectCount(kind="number", context="other", outcome="kept", tokens=2)
    marker = DefectCount(kind="marker", context="other", outcome="dropped", tokens=2)
    first = _complete(
        workdir,
        (
            _note("a", missing_markers=2, defects=(number, other, marker)),
            _note(
                "b",
                missing_markers=1,
                defects=(marker.model_copy(update={"tokens": 1}),),
            ),
        ),
    )
    second = _complete(workdir, (_note("a", defects=(number,)),))
    assert [
        tuple(row.model_dump().values()) for row in defect_rows([first, second])
    ] == [
        (0, "marker", "other", "dropped", 3, 2),
        (0, "number", "lab", "kept", 4, 1),
        (0, "number", "other", "kept", 2, 1),
        (1, "number", "lab", "kept", 4, 1),
    ]


def test_defect_rows_refuses_inconsistent_marker_totals(workdir: PilotWorkdir) -> None:
    """Chybějící značka musí mít odpovídající nezachovaný token diagnostiky."""
    inconsistent = _complete(workdir, (_note("private-id", missing_markers=1),))
    with pytest.raises(
        InvalidInputError,
        match="Počet chybějících značek neodpovídá diagnostice zprávy",
    ) as error:
        defect_rows([inconsistent])
    assert "private-id" not in str(error.value)


def test_pilot_rows_compare_plans_across_windows(workdir: PilotWorkdir) -> None:
    """Pilot srovná různá okna i délky kontextu stejného nastavení."""
    other = workdir.model_copy(
        update={
            "setup": workdir.setup.model_copy(
                update={"window": 1024, "max_model_len": 4096}
            )
        }
    )
    assert [
        (row.window, row.max_model_len) for row in pilot_rows((workdir, other))
    ] == [
        (2048, 2048),
        (1024, 4096),
    ]
