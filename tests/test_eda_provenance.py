"""Provenance renderu EDA: revize, otisk zámku, zdroj dat a verze knihoven."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib.metadata import version
from typing import TYPE_CHECKING, Final

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.synthetic_marker import SyntheticMarker
from mediparse.entrypoints import eda_provenance
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.json_file import StringMappingFile
from mediparse.infrastructure.synthetic_marker import write_marker
from mediparse.infrastructure.table_provenance import write_table_provenance
from tests.git_support import git_output, init_repo, needs_git

if TYPE_CHECKING:
    from pathlib import Path

SHA: Final = "b" * 40
CSV_SHA: Final = hashlib.sha256(b"synthetic CSV").hexdigest()


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    init_repo(root, "a\n")
    (root / "pixi.lock").write_text("zámek\n", encoding="utf-8")
    git_output(root, "add", "pixi.lock")
    git_output(root, "commit", "-q", "-m", "lock")
    return root


def _parquet(tmp_path: Path) -> Path:
    parquet = tmp_path / "parquet"
    parquet.mkdir()
    return parquet


def _read_provenance(root: Path, parquet: Path) -> dict[str, str]:
    out = root / "results" / "provenance.json"
    eda_provenance.run(root, parquet, out)
    return json.loads(out.read_text(encoding="utf-8"))


@needs_git
def test_synthetic_tables_are_named_without_mimic_hashes(tmp_path: Path) -> None:
    """Adresář se synthetic.json je zdroj syntetický a otisky MIMIC v provenance nejsou."""
    parquet = _parquet(tmp_path)
    write_marker(parquet, SyntheticMarker(prefix="canary", rows=12))

    result = _read_provenance(_root(tmp_path), parquet)

    assert result["data_source"] == "syntetické tabulky (prefix canary)"
    assert CSV_SHA not in result.values()
    assert not [key for key in result if key.startswith("csv_sha256")]


@needs_git
def test_synthetic_tables_without_prefix_have_plain_source(tmp_path: Path) -> None:
    """Syntetika bez prefixu nenese v popisku vymyšlený prefix buněk."""
    parquet = _parquet(tmp_path)
    write_marker(parquet, SyntheticMarker(prefix=None, rows=1))

    result = _read_provenance(_root(tmp_path), parquet)

    assert result["data_source"] == "syntetické tabulky"


@needs_git
def test_real_tables_carry_verified_csv_and_parquet_hashes(tmp_path: Path) -> None:
    """Adresář bez značky zveřejní ověřené otisky všech čtených tabulek bez configu."""
    directory = _parquet(tmp_path)
    contents = {
        "discharge": b"synthetic discharge parquet",
        "diagnoses_icd": b"synthetic diagnoses parquet",
    }
    csv_digests = {
        "discharge": hashlib.sha256(b"synthetic discharge CSV").hexdigest(),
        "diagnoses_icd": hashlib.sha256(b"synthetic diagnoses CSV").hexdigest(),
    }
    for name, data in contents.items():
        path = directory / f"{name}.parquet"
        path.write_bytes(data)
        write_table_provenance(
            path, source=f"{name}.csv.gz", source_sha256=csv_digests[name]
        )
    (directory / "unrelated.json").write_text("{}", encoding="utf-8")

    result = _read_provenance(_root(tmp_path), directory)

    assert result["data_source"] == "tabulky parquet ověřené proti vazbě na otisky CSV"
    assert [
        key for key in result if key.startswith(("csv_sha256 ", "parquet_sha256 "))
    ] == [
        "csv_sha256 diagnoses_icd",
        "parquet_sha256 diagnoses_icd",
        "csv_sha256 discharge",
        "parquet_sha256 discharge",
    ]
    assert {
        key: value
        for key, value in result.items()
        if key.startswith(("csv_sha256 ", "parquet_sha256 "))
    } == {
        "csv_sha256 discharge": csv_digests["discharge"],
        "parquet_sha256 discharge": hashlib.sha256(contents["discharge"]).hexdigest(),
        "csv_sha256 diagnoses_icd": csv_digests["diagnoses_icd"],
        "parquet_sha256 diagnoses_icd": hashlib.sha256(
            contents["diagnoses_icd"]
        ).hexdigest(),
    }


@needs_git
def test_missing_table_provenance_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Parquet bez vazby ukončí CLI jako REFUSED a provenance nevznikne."""
    root = _root(tmp_path)
    directory = _parquet(tmp_path)
    (directory / "discharge.parquet").write_bytes(b"synthetic private content")
    out = tmp_path / "provenance.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mediparse-eda-provenance",
            "--root",
            str(root),
            "--parquet",
            str(directory),
            "--out",
            str(out),
        ],
    )
    assert eda_provenance.main() is ExitCode.REFUSED
    assert not out.exists()
    assert "převeďte tabulku znovu" in caplog.text
    assert "synthetic private content" not in caplog.text


@needs_git
def test_changed_table_provenance_is_refused(tmp_path: Path) -> None:
    """EDA odmítne změněný parquet stejnou kontrolou jako kohorta."""
    root = _root(tmp_path)
    directory = _parquet(tmp_path)
    path = directory / "discharge.parquet"
    path.write_bytes(b"synthetic parquet")
    write_table_provenance(path, source="discharge.csv.gz", source_sha256=CSV_SHA)
    path.write_bytes(b"Synthetic parquet")
    out = tmp_path / "provenance.json"

    with pytest.raises(InvalidInputError, match="převeďte tabulku znovu"):
        eda_provenance.run(root, directory, out)
    assert not out.exists()


@needs_git
def test_environment_does_not_override_git_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cizí revize v prostředí nezmění HEAD ani dirty čistého repozitáře EDA."""
    root = _root(tmp_path)
    monkeypatch.setenv("MEDIPARSE_COMMIT", SHA)
    monkeypatch.setenv("MEDIPARSE_DIRTY", "true")

    result = _read_provenance(root, _parquet(tmp_path))

    assert result["commit"] == git_output(root, "rev-parse", "HEAD")
    assert result["dirty"] == "false"


@needs_git
@pytest.mark.parametrize(
    ("name", "dirty"),
    [
        ("pixi.lock", "true"),
        ("results/cohort/manifest.json", "false"),
    ],
)
def test_commit_and_dirty_come_from_git(tmp_path: Path, name: str, dirty: str) -> None:
    """Revize z kořene gitu rozliší změnu zámku od výstupů renderu."""
    root = _root(tmp_path)
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("změna\n", encoding="utf-8")

    result = _read_provenance(root, _parquet(tmp_path))

    assert result["commit"] == git_output(root, "rev-parse", "HEAD")
    assert result["dirty"] == dirty


@needs_git
def test_lock_hash_matches_file(tmp_path: Path) -> None:
    """Otisk pixi.lock je sha256 souboru."""
    root = _root(tmp_path)

    result = _read_provenance(root, _parquet(tmp_path))

    assert (
        result["pixi_lock_sha256"]
        == hashlib.sha256((root / "pixi.lock").read_bytes()).hexdigest()
    )


@needs_git
def test_versions_of_python_and_duckdb(tmp_path: Path) -> None:
    """Provenance nese verzi Pythonu a duckdb."""
    result = _read_provenance(_root(tmp_path), _parquet(tmp_path))

    assert result["python"] == platform.python_version()
    assert result["duckdb"] == version("duckdb")


@needs_git
def test_run_writes_ordered_provenance(tmp_path: Path) -> None:
    """Nástroj zapíše pořadí položek a nezávisle ověřené údaje renderu."""
    root = _root(tmp_path)
    parquet = _parquet(tmp_path)
    write_marker(parquet, SyntheticMarker(prefix="canary", rows=12))
    out = tmp_path / "output" / "provenance.json"
    eda_provenance.run(root, parquet, out)
    actual = json.loads(out.read_text(encoding="utf-8"))
    assert list(actual) == [
        "commit",
        "dirty",
        "pixi_lock_sha256",
        "data_source",
        "python",
        "duckdb",
    ]
    assert actual["commit"] == git_output(root, "rev-parse", "HEAD")
    assert actual["dirty"] == "false"
    assert actual["pixi_lock_sha256"] == hashlib.sha256("zámek\n".encode()).hexdigest()
    assert actual["data_source"] == "syntetické tabulky (prefix canary)"


@needs_git
@pytest.mark.parametrize("valid", [True, False])
def test_main_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, valid: bool
) -> None:
    """CLI předá cesty a prostředí, odmítnutý vstup vrací REFUSED."""
    root = _root(tmp_path)
    parquet = _parquet(tmp_path)
    out = tmp_path / "provenance.json"
    if not valid:
        (parquet / "synthetic.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mediparse-eda-provenance",
            "--root",
            str(root),
            "--parquet",
            str(parquet),
            "--out",
            str(out),
        ],
    )
    assert eda_provenance.main() is (ExitCode.OK if valid else ExitCode.REFUSED)
    assert out.exists() is valid


def test_run_preserves_json_bytes(
    tmp_path: Path,
) -> None:
    """Zápis zachovává konkrétní bajty UTF-8, pořadí, odsazení i koncový řádek."""
    details = {
        "commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "dirty": "false",
        "pixi_lock_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
        "data_source": "syntetické tabulky (prefix ukázka)",
        "python": "3.13.9",
        "duckdb": "1.5.6",
    }
    out = tmp_path / "output" / "provenance.json"
    StringMappingFile(out).write(details)
    assert (
        out.read_bytes()
        == (
            "{\n"
            '  "commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",\n'
            '  "dirty": "false",\n'
            '  "pixi_lock_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",\n'
            '  "data_source": "syntetické tabulky (prefix ukázka)",\n'
            '  "python": "3.13.9",\n'
            '  "duckdb": "1.5.6"\n'
            "}\n"
        ).encode()
    )
