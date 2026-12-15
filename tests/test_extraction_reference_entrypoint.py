"""Reference nad konstruovanými zprávami a nad 400 zprávami smoketestu."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.application.extraction_reference import ExtractionReferenceRun
from mediparse.domain.digest import Loaded
from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints import cohort, extraction_reference
from mediparse.entrypoints.exit_code import ExitCode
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
        terms=REPOSITORY / "config/extraction_terms.json",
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
    """Připraví dvě zprávy jedné hospitalizace a jednu bez entit.

    Returns:
        Cesty ke konstruovaným tabulkám.
    """
    paths = _paths(tmp_path)
    _table(paths.cohort, ("note_id",), [{"note_id": key} for key in ("a", "b", "c")])
    _table(
        paths.discharge,
        ("note_id", "hadm_id"),
        [
            {"note_id": key, "hadm_id": "h" if key != "c" else "empty"}
            for key in ("a", "b", "c")
        ],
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
    expected = sorted((note, cls, key) for note in ("a", "b") for cls, key in pairs)
    table = pq.read_table(constructed.reference)
    assert [tuple(row.values()) for row in table.to_pylist()] == expected
    assert table.schema.names == ["note_id", "entity_class", "entity"]
    assert all(not field.nullable for field in table.schema)
    manifest = json.loads(constructed.manifest.read_text(encoding="utf-8"))
    assert manifest["notes"] == 3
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
    rows = [{"note_id": "a", "hadm_id": "h"}, {"note_id": "b", "hadm_id": "h"}]
    if missing == "hadm_id":
        rows.append({"note_id": "c", "hadm_id": None})
    columns = ("note_id",) if missing == "column" else ("note_id", "hadm_id")
    _table(constructed.discharge, columns, rows)
    assert _run(constructed) is ExitCode.REFUSED
    assert not constructed.reference.exists()
    assert not constructed.manifest.exists()
    assert "private-cell" not in caplog.text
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


@pytest.mark.parametrize(
    "problem",
    ["candidate", "drug-empty", "drug-unnormalized", "factor-prefix", "pool-prefix"],
)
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
    if problem == "candidate":
        config["procedures"]["unknown"] = {}
    elif problem == "drug-empty":
        config["drugs"]["heparin"]["names"] = []
    elif problem == "drug-unnormalized":
        config["drugs"]["heparin"]["names"] = ["Heparin"]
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
