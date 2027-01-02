"""Schéma run manifestu: přísná validace otisků a vnoření prostředí."""

from __future__ import annotations

from typing import Final

import pytest
from pydantic import ValidationError

from mediparse.domain.clinical_text import TextNormalization
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.environment import (
    Environment,
    GpuDevice,
    Hardware,
    SourceRevision,
)
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.matrix import Ablation
from mediparse.domain.model_input import ModelInput, TextPreprocessing
from mediparse.domain.run_manifest import (
    DiagnosticStrip,
    EvaluatedFold,
    EvaluationManifest,
    InferenceManifest,
    RefinementCandidate,
    RunManifest,
    best_refinement,
    ensure_lineage,
    ensure_refinement_lineage,
    ensure_row_folds,
)
from tests.manifest_support import inference_manifest, refinement_manifest

COMMIT: Final = "a" * 40
DIGEST: Final = "b" * 64
HARDWARE: Final = {
    "cpu_model": "Synthetic CPU",
    "logical_cores": 8,
    "available_cores": 2,
    "memory_bytes": 1024,
    "gpus": (),
}


def _input(
    level: TextPreprocessing = TextPreprocessing.NONE,
    *,
    strip: bool = False,
    lemmatized: bool = False,
) -> ModelInput:
    return ModelInput(
        strip_diagnostic_sections=strip, text_preprocessing=level, lemmatized=lemmatized
    )


def _fields(**changes: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "row_id": "row",
        "fold": 0,
        "stage": "classical",
        "ablation": None,
        "tuning_trials": 20,
        "refinement_sha256": DIGEST,
        "dataset_sha256": DIGEST,
        "predictions_sha256": DIGEST,
        "config_sha256": DIGEST,
        "parameters": {"c": 1.0},
        "thresholds": dict.fromkeys(Diagnosis, 0.25),
        "validation_parts": 3,
        "stage_config_sha256": DIGEST,
        "best_epoch": None,
        "converged": True,
        "seed": 0,
        "split_seed": 1,
        "split_folds": 5,
        "split_sha256": DIGEST,
        "diagnostic_strip": None,
        "input": _input(),
        "lemmas_sha256": None,
        "text_normalization": None,
        "model": "sklearn TfidfVectorizer+LinearSVC",
        "model_revision": None,
        "tokenizer_revision": None,
        "hardware": HARDWARE,
        "environment": Environment(
            packages={"python": "3.13.0"},
            source=SourceRevision(commit=COMMIT, dirty=False),
        ),
    }
    return fields | changes


def test_valid_manifest_with_null_revisions() -> None:
    """Platný manifest projde a revize modelu i tokenizeru smí být null."""
    manifest = RunManifest.model_validate(_fields())

    assert manifest.model_revision is None
    assert manifest.tokenizer_revision is None
    assert manifest.environment.source.commit == COMMIT


def test_manifest_requires_hardware() -> None:
    """Manifest bez údajů o stroji nelze vydávat za úplnou provenance."""
    fields = _fields()
    del fields["hardware"]

    with pytest.raises(ValidationError, match="hardware"):
        RunManifest.model_validate(fields)


def test_manifest_records_hardware() -> None:
    """Manifest zachová údaje CPU, paměti a GPU o stroji."""
    fields = _fields()
    dumped = RunManifest.model_validate(fields).model_dump(mode="json")

    assert dumped["hardware"] == HARDWARE | {"gpus": []}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("logical_cores", 0),
        ("available_cores", 0),
        ("memory_bytes", 0),
        ("cpu_model", ""),
        ("latency_seconds", 0.1),
    ],
)
def test_manifest_rejects_invalid_hardware(field: str, value: object) -> None:
    """Manifest odmítne nulové kapacity, prázdný model CPU a měření navíc v HW."""
    with pytest.raises(ValidationError, match=rf"hardware\.{field}"):
        RunManifest.model_validate(_fields(hardware=HARDWARE | {field: value}))


@pytest.mark.parametrize(
    "field", ["dataset_sha256", "config_sha256", "split_sha256", "predictions_sha256"]
)
@pytest.mark.parametrize("digest", ["b" * 63, "b" * 65])
def test_digest_of_other_length_is_rejected(field: str, digest: str) -> None:
    """Hash jiné délky než 64 znaků je odmítnut."""
    with pytest.raises(ValidationError):
        RunManifest.model_validate(_fields(**{field: digest}))


@pytest.mark.parametrize("field", ["seed", "split_seed"])
@pytest.mark.parametrize("seed", [-1, 2**32])
def test_seed_outside_generator_range_is_rejected(field: str, seed: int) -> None:
    """Seed mimo rozsah generátoru manifest odmítne."""
    with pytest.raises(ValidationError):
        RunManifest.model_validate(_fields(**{field: seed}))


@pytest.mark.parametrize("folds", [0, 1])
def test_fewer_than_two_split_folds_are_rejected(folds: int) -> None:
    """Split má aspoň dva foldy, manifest s méně je odmítnut."""
    with pytest.raises(ValidationError):
        RunManifest.model_validate(_fields(split_folds=folds))


def test_extra_field_is_rejected() -> None:
    """Pole navíc je odmítnuto."""
    with pytest.raises(ValidationError):
        RunManifest.model_validate(_fields(started="now"))


@pytest.mark.parametrize("row_id", ["", "Row 1"])
def test_invalid_row_id_is_rejected(row_id: str) -> None:
    """Prázdné id i id mimo skladbu řádku matice manifest odmítne."""
    with pytest.raises(ValidationError):
        RunManifest.model_validate(_fields(row_id=row_id))


def test_manifest_nests_environment_instead_of_flat_fields() -> None:
    """Serializovaný manifest nese ``environment`` a nemá ``packages`` ani ``source`` nahoře."""
    dumped = RunManifest.model_validate(_fields()).model_dump(mode="json")

    assert dumped["environment"] == {
        "packages": {"python": "3.13.0"},
        "source": {"commit": COMMIT, "dirty": False},
    }
    assert "packages" not in dumped
    assert "source" not in dumped


def test_manifest_without_strip_serializes_null() -> None:
    """Bez stripu je ``diagnostic_strip`` ``null``."""
    dumped = RunManifest.model_validate(_fields()).model_dump(mode="json")

    assert dumped["diagnostic_strip"] is None


def test_strip_without_sections_is_rejected() -> None:
    """Záznam stripu bez sekcí nelze zapsat."""
    with pytest.raises(ValidationError):
        DiagnosticStrip.model_validate({"sections": (), "lexicon_sha256": DIGEST})


def test_strip_serializes_sections_as_sorted_list() -> None:
    """Sekce zadané v jiném pořadí jdou do JSON jako seřazený seznam."""
    strip = DiagnosticStrip(sections=("b_section", "a_section"), lexicon_sha256=DIGEST)
    manifest = RunManifest.model_validate(
        _fields(
            diagnostic_strip=strip,
            input=_input(strip=True),
        )
    )

    dumped = manifest.model_dump(mode="json")

    assert dumped["diagnostic_strip"] == {
        "sections": ["a_section", "b_section"],
        "lexicon_sha256": DIGEST,
    }


def test_manifest_without_strip_key_is_rejected() -> None:
    """Klíč ``diagnostic_strip`` je povinný, chybějící klíč není totéž co ``null``."""
    fields = _fields()
    del fields["diagnostic_strip"]

    with pytest.raises(ValidationError, match="diagnostic_strip"):
        RunManifest.model_validate(fields)


def test_strip_with_extra_field_is_rejected() -> None:
    """Záznam stripu s polem navíc je odmítnut."""
    with pytest.raises(ValidationError, match="extra"):
        DiagnosticStrip.model_validate({
            "sections": ("a",),
            "lexicon_sha256": DIGEST,
            "extra": 1,
        })


def test_strip_duplicate_sections_are_merged() -> None:
    """Opakovaný klíč sekce se sloučí, záznam říká, které sekce se odstranily."""
    strip = DiagnosticStrip(sections=("b", "a", "b"), lexicon_sha256=DIGEST)

    assert strip.sections == ("a", "b")


def test_manifest_records_normalization_as_sorted_pairs() -> None:
    """Záznam normalizace se zapíše jako objekt se seřazenými dvojicemi zkratka a tvar."""
    dumped = RunManifest.model_validate(
        _fields(
            input=_input(TextPreprocessing.DICTIONARY),
            text_normalization=TextNormalization(
                variants={"kindey": "kidney", "afib": "atrial fibrillation"},
                acronyms={"DM2": "diabetes", "AF": "atrial fibrillation"},
            ),
        )
    ).model_dump(mode="json")

    assert list(dumped["text_normalization"]["variants"].items()) == [
        ("afib", "atrial fibrillation"),
        ("kindey", "kidney"),
    ]
    assert list(dumped["text_normalization"]["acronyms"].items()) == [
        ("AF", "atrial fibrillation"),
        ("DM2", "diabetes"),
    ]


def test_manifest_without_normalization_is_none() -> None:
    """Bez normalizace pole nese ``None`` a v JSON je ``null``."""
    dumped = RunManifest.model_validate(_fields()).model_dump(mode="json")

    assert dumped["text_normalization"] is None


@pytest.mark.parametrize("field", ["input", "text_normalization"])
def test_manifest_requires_preprocessing_fields(field: str) -> None:
    """Úroveň i záznam slovníků jsou povinné bez výchozí hodnoty."""
    fields = _fields()
    del fields[field]
    with pytest.raises(ValidationError, match=field):
        RunManifest.model_validate(fields)


@pytest.mark.parametrize(
    ("level", "normalization"),
    [
        (TextPreprocessing.NONE, TextNormalization(acronyms={}, variants={})),
        (
            TextPreprocessing.NONE,
            TextNormalization(acronyms={"DM": "diabetes"}, variants={}),
        ),
        (TextPreprocessing.NORMALIZED, None),
        (TextPreprocessing.DICTIONARY, None),
        (
            TextPreprocessing.NORMALIZED,
            TextNormalization(acronyms={}, variants={"kindey": "kidney"}),
        ),
    ],
)
def test_manifest_rejects_inconsistent_preprocessing(
    level: TextPreprocessing, normalization: TextNormalization | None
) -> None:
    """Provenance odmítne rozpor mezi úrovní předzpracování a slovníky."""
    with pytest.raises(ValidationError, match="předzpracování"):
        RunManifest.model_validate(
            _fields(
                input=_input(level),
                text_normalization=normalization,
            )
        )


@pytest.mark.parametrize(
    ("level", "normalization"),
    [
        (TextPreprocessing.NONE, None),
        (
            TextPreprocessing.NORMALIZED,
            TextNormalization(acronyms={"DM": "diabetes"}, variants={}),
        ),
        (TextPreprocessing.DICTIONARY, TextNormalization(acronyms={}, variants={})),
        (
            TextPreprocessing.DICTIONARY,
            TextNormalization(acronyms={}, variants={"kindey": "kidney"}),
        ),
    ],
)
def test_manifest_accepts_consistent_preprocessing(
    level: TextPreprocessing, normalization: TextNormalization | None
) -> None:
    """Úroveň je explicitní i pro slovníkový režim bez definovaných variant."""
    dumped = RunManifest.model_validate(
        _fields(
            input=_input(level),
            text_normalization=normalization,
        )
    ).model_dump(mode="json")
    assert dumped["input"]["text_preprocessing"] == level.value
    assert dumped["text_normalization"] == (
        normalization.model_dump(mode="json") if normalization is not None else None
    )


def test_normalization_as_string_is_rejected() -> None:
    """Bool ani řetězec nejsou záznam normalizace."""
    for value in ("true", True, False):
        with pytest.raises(ValidationError, match="text_normalization"):
            RunManifest.model_validate(_fields(text_normalization=value))


def test_hardware_requires_gpu_devices() -> None:
    """Chybějící pole GPU není totéž co seznam bez zařízení."""
    with pytest.raises(ValidationError, match="gpus"):
        Hardware.model_validate({
            key: value for key, value in HARDWARE.items() if key != "gpus"
        })


@pytest.mark.parametrize(("name", "memory"), [("", 1000), ("Fake GPU", 0)])
def test_gpu_device_requires_name_and_capacity(name: str, memory: int) -> None:
    """Prázdné jméno a nulová kapacita nemohou popsat GPU."""
    with pytest.raises(ValidationError):
        GpuDevice(name=name, memory_total_bytes=memory)


def _evaluation_fields() -> dict[str, object]:
    return {
        "row_id": "row",
        "folds": tuple(
            EvaluatedFold(
                fold=k, training_manifest_sha256=DIGEST, predictions_sha256=DIGEST
            )
            for k in range(2)
        ),
        "dataset_sha256": DIGEST,
        "split_sha256": DIGEST,
        "metrics_sha256": DIGEST,
        "environment": _fields()["environment"],
    }


@pytest.mark.parametrize("field", list(_evaluation_fields()))
def test_evaluation_manifest_requires_every_field(field: str) -> None:
    """Každý článek provenance evaluace je povinný."""
    fields = _evaluation_fields()
    del fields[field]
    with pytest.raises(ValidationError, match=field):
        EvaluationManifest.model_validate(fields)


@pytest.mark.parametrize(
    "field",
    [
        "dataset_sha256",
        "split_sha256",
        "metrics_sha256",
    ],
)
@pytest.mark.parametrize("value", ["b" * 63, "g" * 64, 1])
def test_evaluation_manifest_rejects_invalid_digest(field: str, value: object) -> None:
    """Otisky jsou přísné řetězce SHA-256, nikoli libovolné hodnoty."""
    with pytest.raises(ValidationError, match=field):
        EvaluationManifest.model_validate(_evaluation_fields() | {field: value})


def test_evaluation_manifest_forbids_extra_fields() -> None:
    """Manifest neznámý klíč nepřijme."""
    with pytest.raises(ValidationError, match="extra"):
        EvaluationManifest.model_validate(_evaluation_fields() | {"extra": 1})


def test_evaluation_manifest_is_frozen() -> None:
    """Manifest po validaci nelze měnit."""
    manifest = EvaluationManifest.model_validate(_evaluation_fields())
    with pytest.raises(ValidationError, match="frozen"):
        manifest.row_id = "other"  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    "matching", ["predictions_sha256", "dataset_sha256", "split_sha256"]
)
def test_lineage_names_all_mismatched_fields(matching: str) -> None:
    """Dvě neshody vrátí obě jména, bez otisků nebo identifikátorů."""
    digests = dict.fromkeys(
        ("predictions_sha256", "dataset_sha256", "split_sha256"), "c" * 64
    )
    digests[matching] = DIGEST
    with pytest.raises(InvalidInputError) as error:
        ensure_lineage(
            RunManifest.model_validate(_fields()),
            digests,
            subject="Vstupy evaluace neodpovídají tréninku",
        )
    for field in digests:
        assert (field in str(error.value)) == (field != matching)
    assert "Vstupy evaluace neodpovídají tréninku" in str(error.value)
    assert "c" * 64 not in str(error.value)


def test_matching_training_lineage_is_accepted() -> None:
    """Shodné vstupy pokračují bez výjimky."""
    ensure_lineage(
        RunManifest.model_validate(_fields()),
        {
            "predictions_sha256": DIGEST,
            "dataset_sha256": DIGEST,
            "split_sha256": DIGEST,
        },
        subject="Vstupy evaluace neodpovídají tréninku",
    )


def test_training_manifest_requires_prediction_digest() -> None:
    """Manifest bez vazby na predikce není platná provenance."""
    fields = _fields()
    del fields["predictions_sha256"]
    with pytest.raises(ValidationError, match="predictions_sha256"):
        RunManifest.model_validate(fields)


@pytest.mark.parametrize(
    "field",
    [
        "parameters",
        "thresholds",
        "stage_config_sha256",
        "best_epoch",
        "validation_parts",
        "converged",
    ],
)
def test_training_manifest_requires_tuning_record(field: str) -> None:
    """Parametry, práh, konvergence a explicitní původ ladění jsou povinné."""
    fields = _fields()
    del fields[field]
    with pytest.raises(ValidationError, match=field):
        RunManifest.model_validate(fields)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("thresholds", dict.fromkeys(Diagnosis, float("inf"))),
        ("thresholds", dict.fromkeys(Diagnosis, float("-inf"))),
        ("thresholds", dict.fromkeys(Diagnosis, float("nan"))),
        ("validation_parts", 1),
        ("thresholds", {Diagnosis.DIABETES: 0.3}),
        ("thresholds", dict.fromkeys((*Diagnosis, "other"), 0.3)),
        ("best_epoch", 0),
        ("validation_parts", True),
        ("converged", 1),
    ],
)
def test_training_manifest_rejects_invalid_tuning_record(
    field: str, value: object
) -> None:
    """Práh musí být konečný, CV má aspoň dva foldy a provenance drží přísné typy."""
    with pytest.raises(ValidationError, match=field):
        RunManifest.model_validate(_fields(**{field: value}))


@pytest.mark.parametrize("values", [(0.6, 0.8), (0.8, 0.8)])
def test_refinement_manifest_selects_higher_check_then_first(
    values: tuple[float, float],
) -> None:
    """Vyšší kontrola vítězí; při stejném cíli platí první kandidát."""
    manifest = refinement_manifest()
    candidates = tuple(
        c.model_dump() | {"check_macro_f1": value}
        for c, value in zip(manifest.candidates, values, strict=True)
    )
    winner = "word/linear_svm" if values == (0.6, 0.8) else "word/logreg"
    loser = "word/logreg" if winner == "word/linear_svm" else "word/linear_svm"
    accepted = refinement_manifest(
        candidates=candidates, best_params={"branch": winner}
    )
    assert accepted.winner_branch == winner
    with pytest.raises(ValidationError, match="vítězn"):
        refinement_manifest(candidates=candidates, best_params={"branch": loser})


def test_refinement_manifest_requires_check_and_tuning_budget() -> None:
    """Samotný rozpočet doladění nepokrývá kontrolu poraženého kandidáta."""
    manifest = refinement_manifest()
    with pytest.raises(ValidationError, match="pokrýt"):
        refinement_manifest(completed_trials=manifest.tuning_trials)


def test_refinement_candidate_requires_matching_branch() -> None:
    """Popis kandidáta musí nést stejnou větev jako jeho parametry."""
    candidate = refinement_manifest().candidates[0]
    with pytest.raises(ValidationError, match="Větev kandidáta"):
        RefinementCandidate.model_validate(
            candidate.model_dump() | {"branch": "word/linear_svm"}
        )


@pytest.mark.parametrize("digest", [None, "c" * 64])
def test_manifest_records_lemma_digest(digest: str | None) -> None:
    """Otisk lemmat je explicitní i u běhu bez lemmatizace."""
    assert (
        RunManifest.model_validate(
            _fields(
                lemmas_sha256=digest,
                input=_input(lemmatized=digest is not None),
            )
        ).lemmas_sha256
        == digest
    )


def test_manifest_rejects_invalid_lemma_digest() -> None:
    """Otisk lemmat musí být platný SHA-256."""
    with pytest.raises(ValidationError, match="lemmas_sha256"):
        RunManifest.model_validate(_fields(lemmas_sha256="invalid"))


@pytest.mark.parametrize(
    "changes",
    [
        {"stage_config_sha256": "c" * 64},
        {"tuning_trials": 6},
        {
            "diagnostic_strip": DiagnosticStrip(
                sections=("diagnosis",), lexicon_sha256="d" * 64
            )
        },
        {"dataset_sha256": "c" * 64},
        {"split_sha256": "d" * 64},
        {"stage_config_sha256": "c" * 64, "dataset_sha256": "c" * 64},
    ],
)
def test_refinement_lineage_rejects_mismatch(changes: dict) -> None:
    """Kontrola původu jmenuje všechna rozdílná pole."""
    manifest = refinement_manifest(
        tuning_trials=20, completed_trials=21, split_sha256="c" * 64
    ).model_copy(update=changes)
    with pytest.raises(InvalidInputError) as error:
        ensure_refinement_lineage(
            manifest,
            language=Language.EN,
            stage_config_sha256="b" * 64,
            text_preprocessing=manifest.text_preprocessing,
            tuning_trials=20,
            data={"dataset_sha256": "a" * 64, "split_sha256": "c" * 64},
        )
    assert all(field in str(error.value) for field in changes)


def test_refinement_lineage_accepts_matching_and_foreign_data() -> None:
    """Shodný původ projde, foreign nekontroluje dataset ani split."""
    manifest = refinement_manifest(
        tuning_trials=20, completed_trials=21, split_sha256="c" * 64
    )
    ensure_refinement_lineage(
        manifest,
        language=Language.EN,
        stage_config_sha256="b" * 64,
        text_preprocessing=manifest.text_preprocessing,
        tuning_trials=20,
        data={"dataset_sha256": "a" * 64, "split_sha256": "c" * 64},
    )
    ensure_refinement_lineage(
        manifest.model_copy(update={"dataset_sha256": "c" * 64}),
        language=Language.EN,
        stage_config_sha256="b" * 64,
        text_preprocessing=manifest.text_preprocessing,
        tuning_trials=20,
        data=None,
    )


@pytest.mark.parametrize("field", ["strip_diagnostic_sections", "lemmatized"])
def test_manifest_input_requires_matching_provenance(field: str) -> None:
    """Zapnutá úprava vstupu vyžaduje odpovídající provenance."""
    fields = _fields()
    fields["input"] = ModelInput.model_validate(
        {
            "strip_diagnostic_sections": False,
            "text_preprocessing": TextPreprocessing.NONE,
            "lemmatized": False,
        }
        | {field: True}
    )
    with pytest.raises(ValidationError):
        RunManifest.model_validate(fields)


@pytest.mark.parametrize("folds", [(1, 0), (0, 0), (0, 2), (0,), (0, 1)])
def test_evaluation_folds_must_be_consecutive(folds: tuple[int, ...]) -> None:
    """Manifest povolí jen aspoň dva foldy v pořadí od nuly."""
    fields = _evaluation_fields() | {
        "folds": tuple(
            EvaluatedFold(
                fold=k, training_manifest_sha256=DIGEST, predictions_sha256=DIGEST
            )
            for k in folds
        )
    }
    if folds == (0, 1):
        EvaluationManifest.model_validate(fields)
    else:
        with pytest.raises(ValidationError):
            EvaluationManifest.model_validate(fields)


FOLD_SPECIFIC_FIELDS: Final = (
    "predictions_sha256",
    "thresholds",
    "best_epoch",
    "converged",
    "environment",
    "hardware",
)


@pytest.mark.parametrize("field", FOLD_SPECIFIC_FIELDS)
def test_row_folds_allow_fold_specific_fields(field: str) -> None:
    """Každé pole výslovně povolené protokolem smí být mezi foldy jiné."""
    first = RunManifest.model_validate(_fields())
    second = first.model_copy(update={"fold": 1, field: object()})
    assert ensure_row_folds((first, second), 2) == first.row_id


@pytest.mark.parametrize(
    "field", sorted(set(RunManifest.model_fields) - {*FOLD_SPECIFIC_FIELDS, "fold"})
)
def test_row_folds_require_same_settings(field: str) -> None:
    """Každé další pole nastavení musí být stejné, chyba nese pole a fold."""
    first = RunManifest.model_validate(_fields())
    alternatives = {
        "ablation": Ablation.STRIP,
        "diagnostic_strip": DiagnosticStrip(
            sections=("diagnosis",), lexicon_sha256=DIGEST
        ),
        "text_normalization": TextNormalization(acronyms={}, variants={}),
        "lemmas_sha256": "f" * 64,
        "model_revision": "other",
        "tokenizer_revision": "other",
    }
    second = first.model_copy(update={"fold": 1, field: alternatives.get(field)})
    with pytest.raises(InvalidInputError, match=rf"Fold 1 .*{field}\b"):
        ensure_row_folds((first, second), 2)


@pytest.mark.parametrize("folds", [(0,), (0, 0)])
def test_row_folds_reject_incomplete_or_duplicate_folds(folds: tuple[int, ...]) -> None:
    """Chybějící a opakovaný fold nesplní úplnou řadu od nuly."""
    first = RunManifest.model_validate(_fields())
    with pytest.raises(InvalidInputError, match="foldy"):
        ensure_row_folds(
            tuple(first.model_copy(update={"fold": fold}) for fold in folds), 2
        )


@pytest.mark.parametrize(
    ("folds", "changed", "message"),
    [
        ((0, 2), None, r"Manifesty tréninku mají foldy \[0, 2\], čeká se 0\.\.4\."),
        ((0, 1, 2, 3, 4), 3, r"Fold 3 se od foldu 0 liší v: parameters\."),
    ],
)
def test_row_folds_error_has_context(
    folds: tuple[int, ...], changed: int | None, message: str
) -> None:
    """Chyba jmenuje skutečné a očekávané foldy nebo původ rozdílného nastavení."""
    first = RunManifest.model_validate(_fields())
    trainings = tuple(
        first.model_copy(update={"fold": fold, "parameters": {"other": True}})
        if fold == changed
        else first.model_copy(update={"fold": fold})
        for fold in folds
    )
    with pytest.raises(InvalidInputError, match=message):
        ensure_row_folds(trainings, 5)


def test_lineage_unknown_field_is_programming_error() -> None:
    """Překlep v očekávaném poli se nesmí tvářit jako chyba dat."""
    with pytest.raises(ValueError, match="unknown"):
        ensure_lineage(
            RunManifest.model_validate(_fields()),
            {"unknown": None},
            subject="Původ testu",
        )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("x", 1),
        ("borderline_labels", -1),
        ("max_score_difference", float("inf")),
        ("max_score_difference", -1e-9),
    ],
)
def test_inference_manifest_refuses_invalid_field(field: str, invalid: float) -> None:
    """Manifest odmítne neznámé pole, záporné hodnoty i nekonečný rozdíl."""
    with pytest.raises(ValidationError, match=rf"\n{field}\n"):
        InferenceManifest.model_validate(
            inference_manifest().model_dump() | {field: invalid}
        )


@pytest.mark.parametrize("field", ["borderline_labels", "max_score_difference"])
def test_inference_manifest_requires_agreement_field(field: str) -> None:
    """Souhrn kontroly musí být změřený, výchozí nula chybějící pole nenahradí."""
    fields = inference_manifest().model_dump()
    del fields[field]
    with pytest.raises(ValidationError, match=rf"\n{field}\n\s+Field required"):
        InferenceManifest.model_validate(fields)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ({"a": 0.80, "b": 0.85}, "b"),
        ({"a": 0.85, "b": 0.80}, "a"),
        ({"a": 0.80, "b": 0.80}, "a"),
        ({"a": 0.80}, "a"),
    ],
)
def test_best_refinement(scores: dict[str, float], expected: str) -> None:
    """Ruční porovnání skóre vybírá vyšší a při shodě první řádek."""
    assert (
        best_refinement({
            row: refinement_manifest(best_macro_f1=score)
            for row, score in scores.items()
        })
        == expected
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("language", Language.CS),
        ("dataset_sha256", "0" * 64),
        ("split_sha256", "0" * 64),
        ("stage_config_sha256", "0" * 64),
        ("stage_results_sha256", "0" * 64),
        ("seed", 1),
        ("folds", 3),
        ("tuning_trials", 7),
        ("random_startup_trials", 2),
    ],
)
def test_best_refinement_refuses_different_conditions(
    field: str, value: object
) -> None:
    """Každé pole podmínek se ověřuje a chyba jmenuje řádek i pole."""
    first = refinement_manifest()
    with pytest.raises(InvalidInputError, match=f"řádku b.*{field}"):
        best_refinement({"a": first, "b": first.model_copy(update={field: value})})


def test_best_refinement_allows_changed_config_and_matrix() -> None:
    """Rozšíření jiného stupně a přidání řádku podmínky doladění nemění."""
    first = refinement_manifest()
    other = first.model_copy(
        update={
            "refinement_config_sha256": "0" * 64,
            "matrix_sha256": "1" * 64,
            "best_macro_f1": 0.85,
        }
    )
    assert best_refinement({"a": first, "b": other}) == "b"
