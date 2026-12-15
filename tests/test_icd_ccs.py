"""Otisky původních archivů HCUP CCS pro výkony a diagnózy."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING
from zipfile import ZipFile

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.icd_ccs import load_ccs
from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("name", "sha256"),
    [
        (
            "Single_Level_CCS_2015.zip",
            "a1e31709cc4fa7d67fc254a7421ec9686030098af9225d5f7ba73ae28deaa283",
        ),
        (
            "ccs_pr_icd10pcs_2020_1.zip",
            "12f2527615e62f4beef0f1ae244b832e8e72d82ed06fffa7adbf9bcb9645c44d",
        ),
        (
            "ccs_dx_icd10cm_2019_1.zip",
            "0322901d31bb6c94fedb7a6095bf485b5bc9a2e060d5035d57ad6a1d0432dd26",
        ),
    ],
)
def test_ccs_files_are_unchanged(name: str, sha256: str) -> None:
    """Archivy HCUP zůstávají bajtově shodné s veřejným zdrojem."""
    assert (
        hashlib.sha256((REPOSITORY / "resources/icd" / name).read_bytes()).hexdigest()
        == sha256
    )


@pytest.mark.parametrize("kind", ["missing", "corrupt", "member"])
def test_invalid_ccs_is_refused(tmp_path: Path, kind: str) -> None:
    """Chyba veřejného archivu se přeloží na doménovou výjimku."""
    path = tmp_path / "ccs.zip"
    if kind == "corrupt":
        path.write_text("broken", encoding="utf-8")
    if kind == "member":
        with ZipFile(path, "w"):
            pass
    with pytest.raises(InvalidInputError):
        load_ccs(path, "missing.csv", path)
