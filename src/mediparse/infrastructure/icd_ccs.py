"""Čtení veřejných map HCUP CCS z původních archivů."""

from __future__ import annotations

import csv
import io
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

from mediparse.domain.icd import IcdCode, IcdVersion
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from pathlib import Path


def load_ccs(icd9: Path, member: str, icd10: Path) -> dict[IcdCode, str]:
    """Načte kategorie kódů obou verzí ICD.

    Returns:
        Mapa kódů na kategorii CCS.

    Raises:
        InvalidInputError: Archiv nebo jeho člen chybí nebo je poškozený.
    """
    # ICD-9 má před hlavičkou ještě řádek s poznámkou, ICD-10 začíná hlavičkou.
    return _load_member(icd9, member, IcdVersion.NINE, 2) | _load_member(
        icd10, icd10.stem + ".csv", IcdVersion.TEN, 1
    )


def _load_member(
    path: Path, member: str, version: IcdVersion, skip: int
) -> dict[IcdCode, str]:
    try:
        with ZipFile(path) as archive:
            rows = list(
                csv.reader(io.StringIO(archive.read(member).decode("utf-8-sig")))
            )
        cleaned = [
            (row[0].replace("'", "").strip(), row[1].replace("'", "").strip())
            for row in rows[skip:]
        ]
        return {
            IcdCode(version=version, code=code): category
            for code, category in cleaned
            if code
        }
    except (
        OSError,
        BadZipFile,
        KeyError,
        UnicodeError,
        ValueError,
        IndexError,
    ) as error:
        msg = f"Mapu CCS {path} nelze načíst: {type(error).__name__}."
        raise InvalidInputError(msg) from None
