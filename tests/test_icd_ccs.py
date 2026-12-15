"""Otisky původních archivů HCUP CCS pro výkony a diagnózy."""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING
from zipfile import ZipFile

import pytest

from mediparse.domain.icd import IcdCode, IcdVersion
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


def test_missing_ccs_member_is_refused(tmp_path: Path) -> None:
    """Chybějící člen archivu se ohlásí cestou a typem chyby."""
    path = tmp_path / "ccs.zip"
    with ZipFile(path, "w"):
        pass
    with pytest.raises(InvalidInputError, match=re.escape(str(path)) + r".*KeyError"):
        load_ccs(path, "missing.csv", path)


@pytest.mark.parametrize(
    ("member", "archive", "code9", "code10"),
    [
        ("$dxref 2015.csv", "ccs_dx_icd10cm_2019_1.zip", "01000", "A150"),
        ("$prref 2015.csv", "ccs_pr_icd10pcs_2020_1.zip", "0101", "00800ZZ"),
    ],
)
def test_first_nonempty_codes_are_preserved(
    member: str, archive: str, code9: str, code10: str
) -> None:
    """První neprázdné kódy obou verzí se nesmějí ztratit při přeskočení hlaviček."""
    directory = REPOSITORY / "resources/icd"
    mapping = load_ccs(
        directory / "Single_Level_CCS_2015.zip", member, directory / archive
    )
    assert mapping[IcdCode(version=IcdVersion.NINE, code=code9)] == "1"
    assert mapping[IcdCode(version=IcdVersion.TEN, code=code10)] == "1"
