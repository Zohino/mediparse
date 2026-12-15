"""Reference nad konstruovanými zprávami a nad 400 zprávami smoketestu."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.application.extraction_reference import ExtractionReferenceRun
from mediparse.domain.digest import Loaded
from mediparse.domain.extraction_reference import ReferenceLabels
from mediparse.domain.extraction_scope import ReferenceTable
from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints import cohort, extraction_reference
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.duckdb_reference import DuckDbReference
from mediparse.infrastructure.extraction_config import load_extraction_categories
from mediparse.infrastructure.parquet_file import write_string_table
from mediparse.infrastructure.reference_rules_file import ICD_FILES
from mediparse.infrastructure.table_provenance import write_table_provenance
from tests.reference_support import ICD, reference_rules
from tests.section_support import REPOSITORY_LEXICON
from tests.support import (
    REPOSITORY,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_ENTITY_AGREEMENT,
    REPOSITORY_EXTRACTION_CATEGORIES,
    REPOSITORY_EXTRACTION_TERMS,
    REPOSITORY_INPUT_CORPUS,
    REPOSITORY_POOL_AGREEMENT,
    fixed_revision,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


def _paths(root: Path) -> extraction_reference.ExtractionReferencePaths:
    return extraction_reference.ExtractionReferencePaths(
        cohort=root / "cohort.parquet",
        discharge=root / "discharge.parquet",
        diagnoses=root / "diagnoses_icd.parquet",
        procedures=root / "procedures_icd.parquet",
        prescriptions=root / "prescriptions.parquet",
        candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
        terms=REPOSITORY_EXTRACTION_TERMS,
        icd=ICD,
        reference=root / "reference.parquet",
        manifest=root / "manifest.json",
    )


def _table(
    path: Path, columns: tuple[str, ...], rows: Sequence[Mapping[str, str | None]]
) -> None:
    write_string_table(path, columns, rows)
    write_table_provenance(
        path,
        source="https://mediparse.invalid/synthetic/table",
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


@pytest.fixture
def constructed(tmp_path: Path) -> extraction_reference.ExtractionReferencePaths:
    """Připraví sdílenou hospitalizaci, zprávu bez kódů a zprávu s cizí verzí ICD.

    Returns:
        Cesty ke konstruovaným tabulkám.
    """
    paths = _paths(tmp_path)
    admissions = {
        "synthetic-note-a": "h",
        "synthetic-note-b": "h",
        "synthetic-note-c": "empty",
        "synthetic-note-other-era": "other-era",
    }
    _table(paths.cohort, ("note_id",), [{"note_id": key} for key in admissions])
    _table(
        paths.discharge,
        ("note_id", "hadm_id"),
        [{"note_id": key, "hadm_id": hadm} for key, hadm in admissions.items()],
    )
    diagnoses: list[dict[str, str | None]] = [
        {"hadm_id": "h", "icd_version": str(version), "icd_code": code}
        for version, code in (
            (10, "I480"),
            (10, "I471"),
            (9, "78650"),
            (10, "R079"),
            (10, "R6520"),
            (10, "F17210"),
            (10, " i10 "),
            (9, "I10"),
            (9, "9604"),
            (10, "0BH17EZ"),
        )
    ]
    diagnoses.extend([
        {"hadm_id": "other-era", "icd_version": "9", "icd_code": "I10"},
        {"hadm_id": None, "icd_version": "10", "icd_code": "I10"},
        {"hadm_id": "other", "icd_version": "10", "icd_code": "I10"},
        {"hadm_id": "h", "icd_version": "unknown", "icd_code": "private-cell"},
    ])
    _table(paths.diagnoses, ("hadm_id", "icd_version", "icd_code"), diagnoses)
    _table(
        paths.procedures,
        ("hadm_id", "icd_version", "icd_code"),
        [
            {"hadm_id": "h", "icd_version": str(version), "icd_code": code}
            for version, code in ((9, "9604"), (10, "0BH17EZ"))
        ],
    )
    _table(
        paths.prescriptions,
        ("hadm_id", "drug"),
        [
            {"hadm_id": "h", "drug": name}
            for name in ("ACETAMINOPHEN ", "Acetaminophen", None, "")
        ],
    )
    return paths


def _run(paths: extraction_reference.ExtractionReferencePaths) -> ExitCode:
    return extraction_reference.run(paths=paths, environ={}, revision=fixed_revision)


def test_constructed_reference(
    constructed: extraction_reference.ExtractionReferencePaths,
) -> None:
    """Join replikuje entity hospitalizace, deduplikuje a zachovává populaci."""
    assert _run(constructed) is ExitCode.OK
    pairs = [
        ("diagnoses", key) for key in ("atrial_fibrillation", "106", "sepsis", "98")
    ]
    pairs += [
        ("health_factors", "smoking"),
        ("symptoms", "R07"),
        ("procedures", "216"),
        ("drugs", "acetaminophen"),
    ]
    expected = sorted(
        (note, cls, key)
        for note in ("synthetic-note-a", "synthetic-note-b")
        for cls, key in pairs
    )
    table = pq.read_table(constructed.reference)
    assert [tuple(row.values()) for row in table.to_pylist()] == expected
    assert table.schema.names == ["note_id", "entity_class", "entity"]
    assert all(not field.nullable for field in table.schema)
    manifest = json.loads(constructed.manifest.read_text(encoding="utf-8"))
    assert manifest["notes"] == 4
    assert manifest["invalid_codes"] == {"diagnoses_icd": 1, "procedures_icd": 0}
    assert sum(sum(values.values()) for values in manifest["counts"].values()) == 16
    assert {cls: len(values) for cls, values in manifest["counts"].items()} == {
        "diagnoses": 131,
        "symptoms": 28,
        "procedures": 36,
        "health_factors": 16,
        "drugs": 225,
    }
    for key, path in (
        ("reference", constructed.reference),
        ("cohort", constructed.cohort),
        ("candidates", constructed.candidates),
        ("terms", constructed.terms),
    ):
        assert (
            manifest[key + "_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        )
    assert manifest["icd_sha256"] == {
        name: hashlib.sha256((ICD / name).read_bytes()).hexdigest()
        for name in ICD_FILES
    }
    assert manifest["environment"]["source"] == fixed_revision().model_dump(mode="json")
    assert set(manifest["sources"]) == {
        "discharge",
        "diagnoses_icd",
        "procedures_icd",
        "prescriptions",
    }


@pytest.mark.parametrize("missing", ["discharge", "hadm_id", "column"])
def test_missing_admission_refused(
    constructed: extraction_reference.ExtractionReferencePaths,
    missing: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Zpráva bez protějšku nebo sloupce se odmítne bez výstupu a bez hodnot v logu."""
    rows = [
        {"note_id": "synthetic-note-a", "hadm_id": "h"},
        {"note_id": "synthetic-note-b", "hadm_id": "h"},
    ]
    if missing == "hadm_id":
        rows.append({"note_id": "synthetic-note-c", "hadm_id": None})
    columns = ("note_id",) if missing == "column" else ("note_id", "hadm_id")
    _table(constructed.discharge, columns, rows)
    assert _run(constructed) is ExitCode.REFUSED
    assert not constructed.reference.exists()
    assert not constructed.manifest.exists()
    assert "private-cell" not in caplog.text
    assert "synthetic-note-" not in caplog.text
    if missing != "column":
        assert "hospitalizaci" in caplog.text


@pytest.mark.parametrize("name", ICD_FILES)
@pytest.mark.parametrize("kind", ["missing", "corrupt"])
def test_invalid_map_refused(
    constructed: extraction_reference.ExtractionReferencePaths,
    tmp_path: Path,
    name: str,
    kind: str,
) -> None:
    """Chybějící a poškozené veřejné mapy nevytvoří referenci ani manifest."""
    directory = tmp_path / "icd"
    directory.mkdir()
    for filename in ICD_FILES:
        if filename != name:
            (directory / filename).symlink_to(ICD / filename)
    if kind == "corrupt":
        (directory / name).write_text("invalid map", encoding="utf-8")
    assert _run(replace(constructed, icd=directory)) is ExitCode.REFUSED
    assert not constructed.reference.exists()
    assert not constructed.manifest.exists()


def test_smoketest_counts(tmp_path: Path, synthetic_tables: tuple[Path, Path]) -> None:
    """Ruční počty rozvrhu nad 400 zprávami platí pro celou referenci."""
    discharge, diagnoses = synthetic_tables
    paths = replace(
        _paths(tmp_path),
        discharge=discharge,
        diagnoses=diagnoses,
        procedures=discharge.with_name("procedures_icd.parquet"),
        prescriptions=discharge.with_name("prescriptions.parquet"),
    )
    assert (
        cohort.run(
            paths=cohort.CohortPaths(
                discharge=discharge,
                diagnoses=diagnoses,
                candidates=paths.candidates,
                corpus_rule=REPOSITORY_INPUT_CORPUS,
                cohort=paths.cohort,
                manifest=tmp_path / "cohort-manifest.json",
            ),
            environ={},
            revision=fixed_revision,
        )
        is ExitCode.OK
    )
    assert _run(paths) is ExitCode.OK
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert manifest["notes"] == 400
    nonzero = {}
    for cls, values in manifest["counts"].items():
        nonzero[cls] = {key: count for key, count in values.items() if count}
    assert nonzero == {
        "diagnoses": {
            "diabetes": 94,
            "atrial_fibrillation": 72,
            "ckd": 71,
            "copd": 31,
            "pneumonia": 28,
        },
        "symptoms": {},
        "health_factors": {},
        "procedures": {"216": 200, "54": 134, "222": 80, "58": 58, "47": 3},
        "drugs": {"acetaminophen": 200, "potassium chloride": 80, "heparin": 70},
    }


def test_use_case_refuses_unmatched_before_write() -> None:
    """Pravidlo úplné populace platí i pro jiný zdroj než DuckDB."""
    selected = Mock(notes=3, unmatched_notes=1, counts={})
    source = Mock()
    source.codes.return_value = []
    source.drug_names.return_value = []
    source.select.return_value = nullcontext(selected)
    artifact = Mock()
    artifact.sha256.return_value = "a" * 64
    manifest = Mock()
    with pytest.raises(InvalidInputError, match="hospitalizaci"):
        ExtractionReferenceRun(
            rules=Mock(
                read=Mock(return_value=Loaded(reference_rules(), "b" * 64, "rules"))
            ),
            candidates=artifact,
            icd={},
            cohort=artifact,
            tables=Mock(read=Mock(return_value={})),
            environment=Mock(),
            source=source,
            reference=artifact,
            manifest=manifest,
        ).run()
    selected.write.assert_not_called()
    manifest.write.assert_not_called()


@pytest.mark.parametrize("problem", ["drug-duplicate", "factor-prefix", "pool-prefix"])
def test_invalid_config_refused(
    constructed: extraction_reference.ExtractionReferencePaths,
    tmp_path: Path,
    problem: str,
) -> None:
    """Vadný kandidát, název nebo předpona odmítne krok před zápisem."""
    is_pool = problem == "pool-prefix"
    config = json.loads(
        (constructed.candidates if is_pool else constructed.terms).read_text(
            encoding="utf-8"
        )
    )
    if problem == "drug-duplicate":
        config["drugs"]["warfarin"]["names"].append("heparin")
    elif problem == "factor-prefix":
        config["health_factors"]["smoking"]["icd10_prefixes"] = [" f17"]
    else:
        config["candidates"]["diabetes"]["icd10_prefixes"] = [" e11"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    paths = replace(
        constructed, **({"candidates": path} if is_pool else {"terms": path})
    )
    assert _run(paths) is ExitCode.REFUSED
    assert not paths.reference.exists()
    assert not paths.manifest.exists()


def test_real_manifest_matches_eda() -> None:
    """Commitnutá reference souhlasí přesně s agregáty sešitů 8 a 17."""
    path = REPOSITORY / "results/extraction_reference/manifest.json"
    if not path.exists():
        pytest.skip(
            "Manifest reference nad MIMIC ještě uživatel nevytvořil a necommitnul."
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    categories = load_extraction_categories(
        REPOSITORY_EXTRACTION_CATEGORIES, REPOSITORY_LEXICON
    )
    agreement = json.loads(REPOSITORY_ENTITY_AGREEMENT.read_text(encoding="utf-8"))
    expected = {}
    for cls, category in categories.verified.items():
        expected[cls.value] = {row["klic"]: row["icd"] for row in agreement[category]}
    pool = json.loads(REPOSITORY_POOL_AGREEMENT.read_text(encoding="utf-8"))
    expected["diagnoses"].update({row["klic"]: row["icd"] for row in pool})
    assert manifest["counts"] == expected
    assert {row["celkem"] for rows in agreement.values() for row in rows} == {
        manifest["notes"]
    }
    assert {row["celkem"] for row in pool} == {manifest["notes"]}


def _reference_source(
    paths: extraction_reference.ExtractionReferencePaths,
) -> DuckDbReference:
    return DuckDbReference(
        cohort=paths.cohort,
        discharge=paths.discharge,
        diagnoses=paths.diagnoses,
        procedures=paths.procedures,
        prescriptions=paths.prescriptions,
        out=paths.reference,
    )


def test_reference_spill_follows_output(
    constructed: extraction_reference.ExtractionReferencePaths,
) -> None:
    """Spill vzniká pod rodičem výstupu i tehdy, když rodič ještě neexistuje."""
    source = _reference_source(
        replace(
            constructed,
            reference=constructed.reference.parent / "new/nested/reference.parquet",
        )
    )
    with source.connect() as con:
        assert con.execute("SELECT current_setting('temp_directory')").fetchall() == [
            (str(source.out.parent / "duckdb-tmp"),)
        ]
    assert (source.out.parent / "duckdb-tmp").is_dir()


@pytest.mark.parametrize(
    "table", [ReferenceTable.DIAGNOSES_ICD, ReferenceTable.PRESCRIPTIONS]
)
def test_reference_missing_column_masks_cells(
    constructed: extraction_reference.ExtractionReferencePaths,
    table: ReferenceTable,
) -> None:
    """Chyba sloupce nese jen typ chyby a nemá řetězenou příčinu."""
    is_diagnosis_table = table is ReferenceTable.DIAGNOSES_ICD
    path = constructed.diagnoses if is_diagnosis_table else constructed.prescriptions
    columns = ("hadm_id", "icd_version") if is_diagnosis_table else ("hadm_id",)
    row = dict.fromkeys(columns, "10")
    row["hadm_id"] = "SYNTHETIC_CELL_CANARY"
    write_string_table(path, columns, [row])
    source = _reference_source(constructed)
    read = partial(source.codes, table) if is_diagnosis_table else source.drug_names
    with pytest.raises(InvalidInputError) as caught:
        read()
    assert str(caught.value) == f"Tabulku {table.value} nelze číst: BinderException."
    assert "SYNTHETIC_CELL_CANARY" not in str(caught.value)
    assert caught.value.__cause__ is None


@pytest.mark.parametrize("failure", ["conversion", "parent-file"])
def test_reference_failed_write_masks_cells_and_cleans_output(
    constructed: extraction_reference.ExtractionReferencePaths, failure: str
) -> None:
    """Chyba zápisu s kanárkem uklidí soubor i s neplatným rodičem výstupu."""
    source = _reference_source(constructed)
    labels = ReferenceLabels(
        codes={},
        drugs={"Acetaminophen": reference_rules().drug_entities("Acetaminophen")},
    )
    with source.select(labels) as selected:
        selected.connection.execute(
            "UPDATE reference SET note_id = ?", ["SYNTHETIC_CELL_CANARY"]
        )
        output = selected
        if failure == "conversion":
            selected.connection.execute(
                "ALTER TABLE reference RENAME TO invalid_reference"
            )
            selected.connection.execute(
                "CREATE VIEW reference AS SELECT CAST(note_id AS BIGINT) AS note_id, entity_class, entity FROM invalid_reference"
            )
            selected.out.write_bytes(b"partial")
            error_type = "ConversionException"
        else:
            blocker = selected.out.parent / "blocker"
            blocker.write_text("blocker", encoding="utf-8")
            output = replace(selected, out=blocker / "reference.parquet")
            error_type = "FileExistsError"
        with pytest.raises(InvalidInputError) as caught:
            output.write()
        assert str(caught.value) == f"Referenci extrakce nelze zapsat: {error_type}."
        assert "SYNTHETIC_CELL_CANARY" not in str(caught.value)
        assert caught.value.__cause__ is None
        assert not output.out.exists()


def test_reference_does_not_translate_use_case_errors(
    constructed: extraction_reference.ExtractionReferencePaths,
) -> None:
    """Chyba uvnitř těla use casu není chybou čtení tabulek."""
    with (
        pytest.raises(ValueError, match="use-case-canary") as caught,
        _reference_source(constructed).select(ReferenceLabels(codes={}, drugs={})),
    ):
        int("use-case-canary")
    assert type(caught.value) is ValueError
