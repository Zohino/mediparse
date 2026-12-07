"""Sdílená data testů modelů: predikce, config tréninku a builder souboru splitu."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.application.split_materialization import SplitMaterialization
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Prediction
from mediparse.domain.input_note import InputNote
from mediparse.domain.language import Language
from mediparse.domain.note import note_id, subject_of
from mediparse.domain.split import SharedSplit, SplitConfig
from mediparse.domain.training import TrainingConfig
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from mediparse.infrastructure.split_table import METADATA_KEY, SCHEMA, ParquetSplitTable
from tests.support import FixedArtifact, FixedInput

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.tuning import ParamValue

BEST_PARAMS: Final[dict[str, ParamValue]] = {
    "branch": "word/nb_svm",
    "word.ngram_min": 1,
    "word.ngram_max": 1,
    "word.min_df": 1,
    "word.max_df": 1.0,
    "word.sublinear_tf": True,
    "nb_svm.C": 1.0,
    "nb_svm.alpha": 1.0,
    "nb_svm.beta": 1.0,
}


# Opsáno ručně z best_params v results/refinement/classical_manifest.json;
# po novém doladění přepsat ručně, ne načítat, aby zůstalo nezávislé orákulum.
CLASSICAL_WINNER_PARAMS: Final[dict[str, ParamValue]] = {
    "branch": "word/nb_svm",
    "nb_svm.C": 0.0010449945400770916,
    "nb_svm.alpha": 0.9068078228657931,
    "nb_svm.beta": 0.946780035770038,
    "word.max_df": 0.982561142806759,
    "word.min_df": 9,
    "word.ngram_max": 3,
    "word.ngram_min": 1,
    "word.sublinear_tf": True,
}


SEPARABLE_VOCABULARY: Final = (
    "diabetes insulin glucose metformin hyperglycemia",
    "fracture cast orthopedic surgery splint",
)

SPELLING_VOCABULARY: Final = (
    "metformin 500mg ___yo",
    "metformin 500 mg ___ year old",
)
"""Slova zpráv, která se liší jen zápisem dávky a věku, takže je po normalizaci nerozliší nic."""

ACRONYM_VOCABULARY: Final = (
    "COPD exacerbation",
    "chronic obstructive pulmonary disease exacerbation",
)
"""Slova zpráv, která se liší jen zkratkou a vypsaným názvem diagnózy."""

VARIANT_VOCABULARY: Final = ("T2DM review", "diabetes review")


NEGATIVE_CONTROL: Final = "fracture orthopedic splint"


OVERLAPPING: Final = (
    "diabetes insulin glucose clinic review",
    "fracture cast splint clinic review",
)


def separable_notes(
    patients: int, vocabulary: tuple[str, str] = SEPARABLE_VOCABULARY
) -> list[InputNote]:
    """Zprávy pacientů střídavě s diabetem a bez něj, pacient má 1 až 7 zpráv nepravidelně.

    Args:
        patients: Počet pacientů s ``subject_id`` od 1; diabetes má každý druhý
            počínaje prvním.
        vocabulary: Slova zpráv pozitivních a negativních pacientů; společná
            slova z nich dělají neseparovatelný korpus.

    Returns:
        Zprávy po pacientech v pořadí pacientů.
    """
    notes = []
    for patient in range(patients):
        positive = patient % 2 == 0
        labels = frozenset({Diagnosis.DIABETES} if positive else ())
        notes.extend(
            InputNote(
                note_id(patient + 1, visit),
                patient + 1,
                Language.EN,
                f"{vocabulary[0] if positive else vocabulary[1]} visit {visit}",
                labels,
            )
            for visit in range(1 + (patient * patient * 3 + patient) % 7)
        )
    return notes


def with_negative_controls(notes: Sequence[InputNote]) -> list[InputNote]:
    """Doplní negativní kontrolu každému pacientovi pro CV i po sjednocení synonym.

    Returns:
        Původní zprávy a jedna syntetická kontrola s odlišným textem na pacienta.
    """
    subjects = sorted({note.subject_id for note in notes})
    return list(notes) + [
        InputNote(
            note_id(subject, 999),
            subject,
            Language.EN,
            NEGATIVE_CONTROL,
            frozenset(),
        )
        for subject in subjects
    ]


def sectioned_notes(patients: int) -> list[InputNote]:
    """Zprávy z ``separable_notes`` se sekcemi; rozlišující slova leží jen v diagnostické sekci.

    Neutrální sekce je pro všechny zprávy stejná, takže po stripu se pozitivní a
    negativní zprávy neliší a naučené slovo mizí.

    Args:
        patients: Počet pacientů jako u ``separable_notes``.

    Returns:
        Zprávy se sekcemi ``History of Present Illness`` a ``Discharge Diagnosis``.
    """
    return [
        replace(
            note,
            text=(
                "History of Present Illness:\nclinic review visit\n\n"
                f"Discharge Diagnosis:\n{note.text}\n"
            ),
        )
        for note in separable_notes(patients)
    ]


def prediction(
    note_id: str,
    *,
    score: float,
    diagnosis: Diagnosis = Diagnosis.DIABETES,
    fold: int = 0,
    row_id: str = "row",
) -> Prediction:
    """Predikce, jejíž příznak ``predicted`` plyne ze znaménka skóre.

    Returns:
        Predikce pacienta, kterého určuje ``note_id``, kladná při ``score > 0``.
    """
    return Prediction(
        row_id,
        fold,
        note_id,
        subject_of(note_id),
        diagnosis,
        predicted=score > 0,
        score=score,
    )


def model_input(
    *, strip: bool = False, preprocessing: str = "none", lemmatized: bool = False
) -> dict[str, object]:
    """Volby vstupu ve tvaru JSON pro testy configů a entrypointů.

    Returns:
        Přepínač stripu a úroveň předzpracování s dodanými hodnotami.
    """
    return {
        "strip_diagnostic_sections": strip,
        "text_preprocessing": preprocessing,
        "lemmatized": lemmatized,
    }


def training_config(**overrides: object) -> dict[str, object]:
    """Platný config tréninku ve tvaru JSON; test změní jen pole, o kterém je.

    Returns:
        Slovník s klíči ``row_id``, ``seed``, ``fold``,
        ``parameters``, ``validation_parts`` a ``input``, přepsanými hodnotami z ``overrides``.
    """
    return {
        "row_id": "row",
        "seed": 0,
        "fold": 0,
        "parameters": BEST_PARAMS.copy(),
        "validation_parts": 3,
        "input": model_input(),
    } | overrides


def parsed_training_config(**overrides: object) -> TrainingConfig:
    """Config tréninku z ``training_config`` rozparsovaný jako v produkci.

    Returns:
        ``TrainingConfig`` s přepsanými hodnotami z ``overrides``.
    """
    return TrainingConfig.model_validate_json(json.dumps(training_config(**overrides)))


def split_config_json(**overrides: object) -> dict[str, object]:
    """Platný config splitu ve tvaru JSON; test změní jen pole, o kterém je.

    Returns:
        Slovník s klíči ``seed`` a ``folds``, přepsanými hodnotami z ``overrides``.
    """
    return {"seed": 0, "folds": 2} | overrides


def split_config(**overrides: object) -> SplitConfig:
    """Config splitu z ``split_config_json`` rozparsovaný jako v produkci.

    Returns:
        ``SplitConfig`` s přepsanými hodnotami z ``overrides``.
    """
    return SplitConfig.model_validate_json(json.dumps(split_config_json(**overrides)))


@dataclass(frozen=True)
class _MemoryNotes:
    notes: Sequence[InputNote]

    def read(self) -> tuple[InputNote, ...]:
        return tuple(self.notes)


def write_split(
    path: Path, notes: Sequence[InputNote], **overrides: object
) -> SharedSplit:
    """Zapíše soubor splitu zpráv přes use case kroku ``make_splits``.

    Args:
        path: Cíl ``splits.parquet``.
        notes: Zprávy, jejichž pacienti se rozdělí.
        **overrides: Přepsaná pole ``split_config_json``.

    Returns:
        Zapsaný split s configem.
    """
    step = SplitMaterialization(
        table=_MemoryNotes(notes),
        partitioner=StratifiedGroupFolds(),
        sink=ParquetSplitTable(path),
        config=FixedInput(split_config(**overrides)),
        output=FixedArtifact(source=str(path)),
    )
    return step.run()


def write_raw_split(
    path: Path,
    rows: Sequence[tuple[int, int | None]],
    metadata: dict[str, object] | None,
) -> None:
    """Zapíše soubor splitu mimo adaptér, aby šlo vyrobit stav, který adaptér nezapíše.

    Args:
        path: Cíl souboru.
        rows: Dvojice ``subject_id`` a ``fold``.
        metadata: Obsah metadat splitu; ``None`` soubor zapíše bez nich.
    """
    schema = SCHEMA
    if metadata is not None:
        schema = SCHEMA.with_metadata({METADATA_KEY: json.dumps(metadata).encode()})
    columns = {
        "subject_id": [subject for subject, _ in rows],
        "fold": [fold for _, fold in rows],
    }
    pq.write_table(pa.Table.from_pydict(columns, schema=schema), path)


def diagnosis_notes(notes: Sequence[InputNote]) -> tuple[InputNote, ...]:
    """Odliší pět labelů podle veřejných syntetických pacientských vzorů.

    Returns:
        Zprávy se zachovaným diabetem a čtyřmi odlišnými vzory dalších diagnóz.
    """
    varied = []
    for note in notes:
        present = {
            Diagnosis.DIABETES: note.has_label(Diagnosis.DIABETES),
            Diagnosis.COPD: note.subject_id % 4 < 2,
            Diagnosis.CKD: not note.has_label(Diagnosis.DIABETES),
            Diagnosis.PNEUMONIA: note.subject_id % 4 in {0, 3},
            Diagnosis.ATRIAL_FIBRILLATION: note.subject_id % 3 == 0,
        }
        varied.append(
            replace(note, labels=frozenset(d for d, label in present.items() if label))
        )
    return tuple(varied)
