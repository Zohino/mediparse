"""Nezávislé akceptační příklady vazby a agregátů českého korpusu."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, TypedDict

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mediparse.domain import translation_corpus as corpus
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.digest import text_sha256
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.note import note_id
from mediparse.domain.translation_run import (
    UNKNOWN_BATCH_RUN,
    TranslationBatch,
    TranslationRunLine,
    TranslationUsage,
    translation_usage,
)
from tests.workdir_support import (
    FIRST_START,
    LAST_START,
    PROBE_START,
    batch_line,
    run_line,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from mediparse.domain.translation_plan import Masking

R = datetime.fromisoformat(FIRST_START)
R2 = datetime.fromisoformat(LAST_START)
UNKNOWN = datetime.fromisoformat(PROBE_START)
IDS = tuple(note_id(90000001, k) for k in (1, 2, 3, 4, 9))


class _Example(TypedDict):
    planned: list[corpus.PlannedNote]
    english: list[InputNote]
    czech: list[InputNote]
    quarantine: dict[str, dict[str, list[str]]]
    known_runs: frozenset[datetime]
    usage: TranslationUsage
    masking: Masking


def _example() -> _Example:
    english = [
        InputNote(n, 90000001, Language.EN, text, frozenset())
        for n, text in zip(IDS, ("one", "two", "three"), strict=False)
    ]
    planned = [
        corpus.PlannedNote(n.note_id, text_sha256(n.text), parts)
        for n, parts in zip(
            english,
            (
                (
                    corpus.PlannedPart("[[1]] a", 1, R),
                    corpus.PlannedPart("b ___", 0, R),
                ),
                (corpus.PlannedPart("c", 0, R), corpus.PlannedPart("e", 0, R)),
                (corpus.PlannedPart("d", 0, R),),
            ),
            strict=True,
        )
    ]
    czech = [
        replace(english[0], language=Language.CS, text="___ a\n\nb ___\n"),
        replace(english[2], language=Language.CS, text="d\n"),
    ]
    quarantine = {
        IDS[1]: {"Uříznutý překlad": ["n2-1", "n2-2"], "Prázdný překlad": ["n2-2"]}
    }
    runs = tuple(
        TranslationRunLine.model_validate_json(
            json.dumps({
                k: v
                for k, v in run_line(
                    start.isoformat(), "0" * 64, loaded_seconds=seconds
                ).items()
                if k != "memory_gb"
            })
        )
        for start, seconds in ((R, 100.0), (R2, 260.0))
    )
    batches = tuple(
        TranslationBatch.model_validate_json(
            json.dumps(batch_line(start.isoformat(), 1, seconds, prompt, output))
        )
        for start, seconds, prompt, output in (
            (R, 1700.0, 10, 20),
            (R2, 1540.0, 30, 40),
        )
    )
    return {
        "planned": planned,
        "english": english,
        "czech": czech,
        "quarantine": quarantine,
        "known_runs": frozenset({R, R2}),
        "usage": translation_usage(runs, batches),
        "masking": "[[n]]",
    }


def test_corpus_summary_example() -> None:
    """Příklad A počítá zprávy, části i spotřebu podle ručního orákula."""
    summary = corpus.corpus_summary(**_example())
    assert summary.model_dump() == {
        "notes": 3,
        "translated_notes": 2,
        "quarantined_notes": 1,
        "quarantine_rate": pytest.approx(1 / 3),
        "quarantined_by_defect": {"Uříznutý překlad": 1, "Prázdný překlad": 1},
        "corpus_parts": 3,
        "marker_mismatch_parts": 1,
        "marker_mismatch_rate": pytest.approx(1 / 3),
        "load_gpu_hours": pytest.approx(0.1),
        "translate_gpu_hours": pytest.approx(0.9),
        "gpu_hours": pytest.approx(1.0),
        "prompt_tokens": 40,
        "output_tokens": 60,
    }


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            lambda d: {
                **d,
                "czech": [
                    d["czech"][0],
                    replace(d["english"][1], language=Language.CS, text="c\n\ne\n"),
                    d["czech"][1],
                ],
            },
            f"{corpus.QUARANTINED_IN_CORPUS}: 1",
        ),
        (lambda d: {**d, "czech": d["czech"][:1]}, f"{corpus.MISSING_TRANSLATION}: 1"),
        (
            lambda d: {
                **d,
                "czech": [*d["czech"], replace(d["czech"][-1], note_id=IDS[3])],
            },
            f"{corpus.CORPUS_OUTSIDE_PLAN}: 1",
        ),
        (
            lambda d: {
                **d,
                "english": [
                    replace(d["english"][0], text="changed"),
                    *d["english"][1:],
                ],
            },
            f"{corpus.SOURCE_CHANGED}: 1",
        ),
        (
            lambda d: {
                **d,
                "czech": [
                    replace(d["czech"][0], text="___ a\n\nb ___ x\n"),
                    d["czech"][1],
                ],
            },
            f"{corpus.TRANSLATION_CHANGED}: 1",
        ),
        (
            lambda d: {
                **d,
                "czech": [
                    d["czech"][0],
                    replace(d["czech"][1], labels=frozenset({Diagnosis.CKD})),
                ],
            },
            f"{corpus.LABELS_CHANGED}: 1",
        ),
        (
            lambda d: {
                **d,
                "quarantine": {**d["quarantine"], IDS[4]: {"Prázdný překlad": ["n9"]}},
            },
            f"{corpus.QUARANTINE_OUTSIDE_PLAN}: 1",
        ),
        (
            lambda d: {
                **d,
                "planned": [
                    *d["planned"][:2],
                    replace(
                        d["planned"][2],
                        parts=(replace(d["planned"][2].parts[0], run=UNKNOWN),),
                    ),
                ],
            },
            f"{corpus.UNKNOWN_OUTPUT_RUN}: 1",
        ),
        (
            lambda d: {**d, "english": [d["english"][0], d["english"][2]]},
            f"{corpus.PLAN_OUTSIDE_COHORT}: 1",
        ),
        (
            lambda d: {
                **d,
                "english": [*d["english"], replace(d["english"][-1], note_id=IDS[3])],
            },
            f"{corpus.COHORT_OUTSIDE_PLAN}: 1",
        ),
        (
            lambda d: {
                **d,
                "czech": [d["czech"][0], replace(d["czech"][1], language=Language.EN)],
            },
            f"{corpus.WRONG_CZECH_LANGUAGE}: 1",
        ),
        (
            lambda d: {
                **d,
                "english": [
                    *d["english"][:2],
                    replace(d["english"][2], language=Language.CS),
                ],
            },
            f"{corpus.WRONG_ENGLISH_LANGUAGE}: 1",
        ),
        (
            lambda d: {
                **d,
                "planned": [d["planned"][1], d["planned"][0], d["planned"][2]],
            },
            f"{corpus.UNSORTED_STREAM}: plán",
        ),
        (
            lambda d: {
                **d,
                "english": [d["english"][1], d["english"][0], d["english"][2]],
            },
            f"{corpus.UNSORTED_STREAM}: anglická kohorta",
        ),
        (
            lambda d: {**d, "czech": list(reversed(d["czech"]))},
            f"{corpus.UNSORTED_STREAM}: český korpus",
        ),
        (
            lambda d: {**d, "czech": [d["czech"][0], *d["czech"]]},
            f"{corpus.UNSORTED_STREAM}: český korpus",
        ),
        (
            lambda d: {**d, "planned": []},
            f"{corpus.COHORT_OUTSIDE_PLAN}: 3; {corpus.CORPUS_OUTSIDE_PLAN}: 2; {corpus.QUARANTINE_OUTSIDE_PLAN}: 1; {corpus.EMPTY_PLAN}: 1",
        ),
        (
            lambda d: {
                **d,
                "czech": [],
                "quarantine": {**d["quarantine"], IDS[0]: {}, IDS[2]: {}},
            },
            f"{corpus.EMPTY_CORPUS}: 1",
        ),
        (
            lambda d: {**d, "planned": [d["planned"][0], d["planned"][2]]},
            f"{corpus.COHORT_OUTSIDE_PLAN}: 1; {corpus.QUARANTINE_OUTSIDE_PLAN}: 1",
        ),
        (lambda d: {**d, "english": []}, f"{corpus.PLAN_OUTSIDE_COHORT}: 3"),
    ],
    ids=[
        "quarantined",
        "missing",
        "extra-czech",
        "source",
        "text",
        "labels",
        "extra-quarantine",
        "run",
        "missing-english",
        "extra-english",
        "language-cs",
        "language-en",
        "plan-order",
        "en-order",
        "cs-order",
        "duplicate",
        "empty-plan",
        "empty-corpus",
        "missing-middle-plan",
        "empty-english",
    ],
)
def test_corpus_summary_refuses(
    change: Callable[[_Example], _Example], expected: str
) -> None:
    """Změna příkladu vyvolá přesná pravidla a počty bez úniku ID."""
    with pytest.raises(InvalidInputError) as error:
        corpus.corpus_summary(**change(_example()))
    assert str(error.value) == expected
    assert all(n not in str(error.value) for n in IDS)


def test_translation_usage_refuses_unknown_run() -> None:
    """Čas dávky se nesmí připsat neznámému běhu."""
    batch = TranslationBatch.model_validate_json(
        json.dumps(batch_line(R.isoformat(), 1))
    )
    with pytest.raises(InvalidInputError, match=UNKNOWN_BATCH_RUN):
        translation_usage((), (batch,))


@given(st.lists(st.booleans(), min_size=1, max_size=30).filter(any))
def test_corpus_summary_partition(translated: list[bool]) -> None:
    """Karanténa a překlady tvoří disjunktní úplné rozdělení plánu."""
    english = sorted(
        (
            InputNote(note_id(90000001, i), 90000001, Language.EN, "en", frozenset())
            for i in range(1, len(translated) + 1)
        ),
        key=lambda n: n.note_id,
    )
    planned = [
        corpus.PlannedNote(
            n.note_id, text_sha256(n.text), (corpus.PlannedPart("cs", 0, R),)
        )
        for n in english
    ]
    czech = [
        replace(n, language=Language.CS, text="cs\n")
        for n, yes in zip(english, translated, strict=True)
        if yes
    ]
    quarantine = {
        n.note_id: {"vada": ["část"]}
        for n, yes in zip(english, translated, strict=True)
        if not yes
    }
    summary = corpus.corpus_summary(
        planned,
        english,
        czech,
        quarantine,
        frozenset({R}),
        TranslationUsage(
            load_gpu_hours=0.0,
            translate_gpu_hours=0.0,
            gpu_hours=0.0,
            prompt_tokens=0,
            output_tokens=0,
        ),
        "[[n]]",
    )
    assert summary.translated_notes + summary.quarantined_notes == summary.notes
    assert sum(summary.quarantined_by_defect.values()) == summary.quarantined_notes
