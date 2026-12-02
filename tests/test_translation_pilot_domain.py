"""Ruční orákula agregace pilotu a odmítnutí neporovnatelných běhů."""

from __future__ import annotations

from datetime import datetime

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_pilot import (
    NoteTranslation,
    PilotWorkdir,
    TranslationBatch,
    TranslationPilotRow,
    TranslationRunLine,
    pilot_rows,
)
from mediparse.domain.translation_plan import Decoding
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
            "truncated_parts": 0,
            "empty_parts": 0,
            "missing_markers": 0,
            "extra_markers": 0,
            "duplicated_markers": 0,
        }
        | changes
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
        model="model",
        revision=REVISION,
        window=2048,
        outputs_sha256="e" * 64,
        dtype="bfloat16",
        decoding=Decoding(temperature=0.0, stop_token_ids=(1, 106)),
        masking=None,
        max_model_len=2048,
        mid_section_parts=1,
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
            gpu="NVIDIA RTX PRO 6000",
            window=2048,
            max_model_len=2048,
            mid_section_parts=1,
            empty_parts=0,
            notes_truncated=0,
            notes_marker_problems=0,
            missing_markers=0,
            extra_markers=0,
            duplicated_markers=0,
            notes_flagged=0,
            length_ratio_p5=1.0,
            length_ratio_p50=1.0,
            length_ratio_p95=1.0,
            notes=3,
            parts=6,
            prompt_tokens=550,
            output_tokens=960,
            truncated_parts=1,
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
    changed = workdir.model_copy(
        update={
            "notes": (_note("n1", 2), _note("n2")),
            "batches": (workdir.batches[0].model_copy(update={"requests": 3}),),
        }
    )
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
    changed = workdir.model_copy(
        update={
            "notes": (
                *tuple(_note(f"n{index}") for index in range(19)),
                _note("last", 2),
            ),
            "batches": (workdir.batches[0].model_copy(update={"requests": 21}),),
        }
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
        ("masking", "porovnatelné"),
        ("revision", "porovnatelné"),
        ("decoding", "porovnatelné"),
        ("no_requests", "požadavky i běhy"),
        ("no_runs", "požadavky i běhy"),
        ("run_hash", "Otisk požadavků běhu"),
        ("batches", "stejnou velikost dávky"),
        ("gpus", "stejnou kartu GPU"),
        ("unknown_run", "neznámý běh"),
        ("incomplete", "Počet požadavků dávek"),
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
        "note_set": {"notes": (_note("different"), _note("b", 3), _note("c", 2))},
        "model": {"model": "other"},
        "dtype": {"dtype": "float16"},
        "masking": {"masking": "[[n]]"},
        "revision": {"revision": "f" * 40},
        "decoding": {"decoding": Decoding(temperature=0.5, stop_token_ids=(1, 106))},
        "no_requests": {"notes": (), "batches": ()},
        "no_runs": {"runs": ()},
        "run_hash": {"runs": (run.model_copy(update={"requests_sha256": "b" * 64}),)},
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
        "masking",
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
    changed = workdir.model_copy(
        update={
            "notes": (
                _note("A", target_chars=120, truncated_parts=1),
                _note("B", source_chars=200, target_chars=100, empty_parts=1),
                _note("C", extra_markers=1),
                _note("D", target_chars=80),
            ),
            "batches": (workdir.batches[0],),
            "max_model_len": 6554,
        }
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
    changed = workdir.model_copy(
        update={
            "notes": tuple(
                _note(f"n{value}", target_chars=value) for value in range(1, 21)
            ),
            "batches": (workdir.batches[0].model_copy(update={"requests": 20}),),
        }
    )
    (row,) = pilot_rows((changed,))
    assert (row.length_ratio_p5, row.length_ratio_p95) == (0.01, 0.19)
