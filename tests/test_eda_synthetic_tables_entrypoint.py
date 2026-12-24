"""CLI EDA zapisuje celý manifest až po validaci všech zdrojů korpusu."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Final

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.domain.synthetic_marker import SyntheticMarker
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.mimic_inventory import read_manifest
from mediparse.infrastructure.synthetic_marker import MARKER_NAME, read_marker
from mediparse.synthetic.entrypoints.eda_synthetic_tables import run
from mediparse.synthetic.entrypoints.synthetic_mimic import SyntheticMimicPaths
from mediparse.synthetic.entrypoints.synthetic_mimic import run as run_mimic
from mediparse.synthetic.infrastructure.plans_file import PlansFile
from mediparse.synthetic.infrastructure.synthetic_tables import SYNTHETIC_MIMIC_TABLES
from tests.support import (
    REPOSITORY,
    REPOSITORY_CORPUS,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_MIMIC_MANIFEST,
    REPOSITORY_PLANS,
)
from tests.synthetic_support import PLANS, PREFIX, TOKEN_PATTERN, remove_section_tokens

EXPECTED_NOTES: Final = 400


def _arguments(out: Path, **overrides: Path) -> list[str]:
    root = out.parent / "repo"
    shutil.copytree(REPOSITORY / "config", root / "config")
    plans = root / "resources/synthetic/plans.jsonl"
    plans.parent.mkdir(parents=True)
    shutil.copyfile(REPOSITORY_PLANS, plans)
    manifest = root / "results/mimic/manifest.json"
    manifest.parent.mkdir(parents=True)
    shutil.copyfile(REPOSITORY_MIMIC_MANIFEST, manifest)
    source = root / SYNTHETIC_MIMIC_TABLES
    assert (
        run_mimic(
            paths=SyntheticMimicPaths(
                plans=REPOSITORY_PLANS,
                corpus=REPOSITORY_CORPUS,
                candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
                manifest=REPOSITORY_MIMIC_MANIFEST,
                discharge=source / "discharge.parquet",
                diagnoses=source / "diagnoses_icd.parquet",
                procedures=source / "procedures_icd.parquet",
                prescriptions=source / "prescriptions.parquet",
                patients=source / "patients.parquet",
                artifacts=root / SYNTHETIC_MIMIC_TABLES.parent,
            )
        )
        is ExitCode.OK
    )
    destinations = {
        "manifest": manifest,
        "lexicon": root / "config/section_headers.json",
        "plans": plans,
    }
    for name, path in overrides.items():
        destination = destinations[name]
        destination.unlink()
        if path.exists():
            shutil.copyfile(path, destination)
    return ["--root", str(root), "--out", str(out), "--prefix", PREFIX]


def test_writes_manifest_tables_and_marker(tmp_path: Path) -> None:
    """Všechny tabulky manifestu mají řetězcové sloupce; značka počítá zprávy korpusu."""
    out = tmp_path / "tables"
    assert run(_arguments(out)) is ExitCode.OK
    shapes = read_manifest(REPOSITORY_MIMIC_MANIFEST)
    assert {path.stem for path in out.glob("*.parquet")} == set(shapes)
    for name, shape in shapes.items():
        table = pq.read_table(out / f"{name}.parquet")
        assert table.column_names == list(shape.columns)
        assert all(field.type == pa.string() for field in table.schema)
        assert table.num_rows > 0
    assert pq.read_table(out / "discharge.parquet").num_rows == EXPECTED_NOTES
    assert read_marker(out) == SyntheticMarker(prefix=PREFIX, rows=EXPECTED_NOTES)
    originals = {
        path.stem: path.read_text(encoding="utf-8")
        for path in (REPOSITORY_CORPUS / "en").glob("*.txt")
    }
    notes = pq.read_table(out / "discharge.parquet").to_pylist()
    for note in notes:
        note_id = note["note_id"].removeprefix(f"{PREFIX}-discharge-note_id-")
        text = remove_section_tokens(note["text"])
        assert text.endswith("\n" + originals[note_id])
    targets = pq.read_table(out / "mimic-iv-bhc.parquet").to_pylist()
    assert all(TOKEN_PATTERN.search(row["target"]) for row in targets)


@pytest.mark.parametrize("source", ["manifest", "lexicon", "plans"])
def test_invalid_source_is_refused_without_output(tmp_path: Path, source: str) -> None:
    """Chybějící manifest, neplatný lexikon a nespárované plány nezanechají výstup."""
    broken = tmp_path / "broken.json"
    if source == "lexicon":
        broken.write_text("{", encoding="utf-8")
    elif source == "plans":
        PlansFile(broken).save(PLANS)
    out = tmp_path / "tables"
    assert run(_arguments(out, **{source: broken})) is ExitCode.REFUSED
    assert not out.exists()


def test_invalid_last_table_leaves_no_partial_output(tmp_path: Path) -> None:
    """Validace poslední tabulky předchází zápisu první tabulky."""
    manifest = json.loads(REPOSITORY_MIMIC_MANIFEST.read_text(encoding="utf-8"))
    manifest["tables"][-1]["columns"] = []
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "tables"
    assert run(_arguments(out, manifest=path)) is ExitCode.REFUSED
    assert not out.exists()


@pytest.mark.parametrize("missing", ["column", "table"])
def test_manifest_omitting_corpus_facts_leaves_no_output(
    tmp_path: Path,
    missing: str,
) -> None:
    """Odmítnutí ztráty korpusového sloupce nebo tabulky předchází všem zápisům."""
    manifest = json.loads(REPOSITORY_MIMIC_MANIFEST.read_text(encoding="utf-8"))
    if missing == "column":
        admission = next(
            table
            for table in manifest["tables"]
            if table["file"] == "admissions.csv.gz"
        )
        admission["columns"].remove("race")
    else:
        manifest["tables"] = [
            table for table in manifest["tables"] if table["file"] != "patients.csv.gz"
        ]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "tables"
    assert run(_arguments(out, manifest=path)) is ExitCode.REFUSED
    assert not out.exists()


def test_source_without_marker_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Neoznačený zdroj se nesmí vydávat za syntetický."""
    out = tmp_path / "tables"
    arguments = _arguments(out)
    root = Path(arguments[arguments.index("--root") + 1])
    (root / SYNTHETIC_MIMIC_TABLES / MARKER_NAME).unlink()
    assert run(arguments) is ExitCode.REFUSED
    assert "Zdroj tabulek EDA nemá značku syntetiky synthetic.json." in caplog.messages
    assert not out.exists()
