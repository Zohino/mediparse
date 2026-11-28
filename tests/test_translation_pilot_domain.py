"""Ruční orákula agregace pilotu a odmítnutí neporovnatelných běhů."""

from __future__ import annotations

import json

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_pilot import (
    PilotWorkdir,
    TranslationBatch,
    TranslationPilotRow,
    TranslationRunLine,
    pilot_rows,
)
from tests.workdir_support import (
    FIRST_START,
    LAST_START,
    REVISION,
    batch_line,
    run_line,
)


@pytest.fixture
def workdir() -> PilotWorkdir:
    """Šest částí tří zpráv s ručně spočítanými tokeny a časy.

    Returns:
        Vstup bez souborů a I/O.
    """
    record = run_line(LAST_START, "a" * 64, batch=4, gpu="NVIDIA RTX PRO 6000")
    record.pop("memory_gb")
    return PilotWorkdir(
        requests_sha256="a" * 64,
        model="model",
        revision=REVISION,
        window=2048,
        note_ids=("a", "b", "b", "b", "c", "c"),
        runs=(TranslationRunLine.model_validate_json(json.dumps(record)),),
        batches=tuple(
            TranslationBatch.model_validate_json(json.dumps(batch))
            for batch in (
                batch_line(LAST_START, 4, 10.0, 400, 700, truncated=0),
                batch_line(LAST_START, 2, 5.5, 150, 260, truncated=1),
            )
        ),
    )


def test_pilot_rows_match_hand_computation(workdir: PilotWorkdir) -> None:
    """Pořadí nad [1, 2, 3] dává p50=2, p95=3; tokeny a časy se sčítají."""
    assert pilot_rows([workdir]) == (
        TranslationPilotRow(
            batch=4,
            gpu="NVIDIA RTX PRO 6000",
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
            "note_ids": ("n1", "n1", "n2"),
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
            "note_ids": (*tuple(f"n{index}" for index in range(19)), "last", "last"),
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
            "started": TranslationBatch.model_validate_json(
                json.dumps(batch_line(FIRST_START, 1))
            ).run,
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
        ("empty", "stejným otiskem"),
        ("hashes", "stejným otiskem"),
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
        "hashes": {
            "requests_sha256": "b" * 64,
            "runs": (
                run.model_copy(update={"requests_sha256": "b" * 64, "batch": 256}),
            ),
        },
        "no_requests": {"note_ids": (), "batches": ()},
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
    if case in {"hashes", "gpus"}:
        workdirs.insert(
            0,
            workdir.model_copy(
                update={"runs": (run.model_copy(update={"batch": 25}),)}
            ),
        )
    with pytest.raises(InvalidInputError, match=message):
        pilot_rows(workdirs)
