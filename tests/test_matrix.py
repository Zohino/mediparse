"""Matice vítězů a ablace proti jejich referenčnímu vstupu."""

import json

import pytest
from pydantic import ValidationError

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.matrix import Ablation, ExperimentMatrix, MatrixRow
from mediparse.domain.model_input import TextForm, TextPreprocessing
from mediparse.infrastructure.matrix_manifest import load_matrix
from tests.support import MATRIX_ROWS, REPOSITORY_MATRIX


def _row(ablation: Ablation | None = None) -> MatrixRow:
    return MatrixRow(
        id="en-svm",
        language=Language.EN,
        stage="classical",
        text_form=TextForm.DICTIONARY,
        ablation=ablation,
    )


@pytest.mark.parametrize(
    ("ablation", "expected"),
    [
        (None, (False, "dictionary", False)),
        (Ablation.STRIP, (True, "dictionary", False)),
        (Ablation.NONORM, (False, "none", False)),
        (Ablation.NOVARIANTS, (False, "normalized", False)),
        (Ablation.LEMMATIZED, (False, "none", True)),
    ],
)
def test_ablation_input(ablation: Ablation | None, expected: tuple) -> None:
    """Každá ablace odvodí ručně určený vstup vítěze."""
    value = _row(ablation).input(TextPreprocessing.DICTIONARY)
    assert (
        value.strip_diagnostic_sections,
        value.text_preprocessing,
        value.lemmatized,
    ) == expected


@pytest.mark.parametrize("ablation", list(Ablation))
def test_ablation_changes_exactly_one_axis(ablation: Ablation) -> None:
    """Proti referenci se mění přesně jedna osa."""
    value = _row(ablation).input(TextPreprocessing.DICTIONARY).model_dump()
    reference = (
        _row(ablation.reference).input(TextPreprocessing.DICTIONARY).model_dump()
    )
    assert sum(value[key] != reference[key] for key in value) == 1


@pytest.mark.parametrize(
    ("ablation", "tuned"),
    [
        (Ablation.NONORM, TextPreprocessing.NONE),
        (Ablation.NOVARIANTS, TextPreprocessing.NORMALIZED),
        (Ablation.NOVARIANTS, TextPreprocessing.NONE),
    ],
)
def test_ablation_without_effect_is_rejected(
    ablation: Ablation, tuned: TextPreprocessing
) -> None:
    """Porovnání beze změny vstupu nic neměří."""
    with pytest.raises(InvalidInputError, match="en-svm"):
        _row(ablation).input(tuned)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"id": "a", "stage": "classical"}],
        [
            {"id": "a", "language": "en", "stage": "classical"},
            {"id": "a", "language": "en", "stage": "networks"},
        ],
        [
            {"id": "a", "language": "en", "stage": "classical"},
            {"id": "b", "language": "en", "stage": "classical"},
        ],
        [{"id": "a", "language": "en", "stage": "Stage-1"}],
        [{"id": "a", "language": "en", "stage": "classical", "model": "svm"}],
    ],
)
def test_invalid_matrix_is_rejected(rows: list) -> None:
    """Prázdná matice, duplicity, neplatný stupeň a staré osy neprojdou."""
    with pytest.raises(ValidationError):
        ExperimentMatrix.model_validate_json(
            json.dumps({
                "tuning_trials": 20,
                "rows": [{"text_form": "dictionary", **row} for row in rows],
            })
        )


def test_repository_manifest_is_valid() -> None:
    """Pořadí řádků a společný rozpočet odpovídají briefu."""
    matrix = load_matrix(REPOSITORY_MATRIX)
    assert [row.id for row in matrix.rows] == list(MATRIX_ROWS)
    assert matrix.tuning_trials == 20
    assert matrix.row("en-classical") == matrix.rows[0]
    with pytest.raises(InvalidInputError):
        matrix.row("missing")


def test_lemmatized_winner_without_normalization_is_valid() -> None:
    """Lemmata mění vstup i vítězi, který už normalizaci nepoužíval."""
    value = _row(Ablation.LEMMATIZED).input(TextPreprocessing.NONE)
    assert value.lemmatized is True
    assert value.text_preprocessing is TextPreprocessing.NONE


@pytest.mark.parametrize("ablation", list(Ablation))
def test_czech_ablation_is_rejected(ablation: Ablation) -> None:
    """České ablace zatím nejsou schválené."""
    with pytest.raises(ValidationError):
        MatrixRow(
            id="cs",
            language=Language.CS,
            stage="classical",
            text_form=TextForm.LEMMAS,
            ablation=ablation,
        )


def test_languages_share_stage() -> None:
    """Jazyk rozlišuje jinak shodné osy, dva české řádky neprojdou."""
    en = _row()
    cs = MatrixRow(
        id="cs", language=Language.CS, stage="classical", text_form=TextForm.LEMMAS
    )
    ExperimentMatrix(tuning_trials=20, rows=(en, cs))
    with pytest.raises(ValidationError):
        ExperimentMatrix(
            tuning_trials=20, rows=(cs, cs.model_copy(update={"id": "other"}))
        )


@pytest.mark.parametrize(
    ("language", "text_form", "tuned", "expected"),
    [
        (
            Language.EN,
            TextForm.DICTIONARY,
            TextPreprocessing.DICTIONARY,
            (False, "dictionary", False),
        ),
        (
            Language.EN,
            TextForm.ORIGINAL,
            TextPreprocessing.NONE,
            (False, "none", False),
        ),
        (Language.CS, TextForm.LEMMAS, TextPreprocessing.NONE, (False, "none", True)),
        (
            Language.CS,
            TextForm.ORIGINAL,
            TextPreprocessing.NONE,
            (False, "none", False),
        ),
        (
            Language.EN,
            TextForm.ORIGINAL,
            TextPreprocessing.DICTIONARY,
            (False, "none", False),
        ),
        (
            Language.CS,
            TextForm.ORIGINAL,
            TextPreprocessing.DICTIONARY,
            (False, "none", False),
        ),
        (
            Language.CS,
            TextForm.LEMMAS,
            TextPreprocessing.DICTIONARY,
            (False, "none", True),
        ),
    ],
)
def test_text_form_input(
    language: Language, text_form: TextForm, tuned: TextPreprocessing, expected: tuple
) -> None:
    """Podoby odpovídají definici původního textu, slovníku a lemmat."""
    value = MatrixRow(
        id="row", language=language, stage="classical", text_form=text_form
    ).input(tuned)
    assert (
        value.strip_diagnostic_sections,
        value.text_preprocessing,
        value.lemmatized,
    ) == expected


@pytest.mark.parametrize(
    ("language", "text_form"),
    [(Language.CS, TextForm.DICTIONARY), (Language.EN, TextForm.LEMMAS)],
)
def test_text_form_of_other_language_is_rejected(
    language: Language, text_form: TextForm
) -> None:
    """Jazyk odmítá podobu vyhrazenou druhému jazyku."""
    with pytest.raises(ValidationError, match="povolené podoby"):
        MatrixRow(id="row", language=language, stage="classical", text_form=text_form)


def test_text_form_distinguishes_matrix_axes() -> None:
    """Dvě podoby stejného stupně projdou, opakovaná podoba ne."""
    dictionary = _row()
    original = dictionary.model_copy(
        update={"id": "original", "text_form": TextForm.ORIGINAL}
    )
    ExperimentMatrix(tuning_trials=20, rows=(dictionary, original))
    with pytest.raises(ValidationError, match="stejné osy"):
        ExperimentMatrix(
            tuning_trials=20,
            rows=(dictionary, dictionary.model_copy(update={"id": "other"})),
        )


def test_text_form_is_required() -> None:
    """Jinak platný řádek musí podobu textu uvést výslovně."""
    with pytest.raises(ValidationError, match="text_form"):
        MatrixRow.model_validate({
            "id": "en-classical",
            "language": Language.EN,
            "stage": "classical",
        })
