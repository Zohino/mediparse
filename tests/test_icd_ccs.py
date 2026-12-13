"""Otisky původních archivů HCUP CCS pro výkony a diagnózy."""

import hashlib

import pytest

from tests.support import REPOSITORY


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
