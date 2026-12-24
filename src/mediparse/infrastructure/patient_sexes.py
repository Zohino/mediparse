"""Čtení reference pohlaví z tabulky patients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.sex import Sex
from mediparse.infrastructure.parquet_file import read_string_columns

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.domain.identity import SubjectId


@dataclass(frozen=True)
class ParquetPatientSexes:
    """Jednoznačné pohlaví pacientů v řetězcových sloupcích parquetu."""

    path: Path

    def read(self) -> dict[SubjectId, Sex]:
        """Načte a ověří všechny pacienty bez zveřejnění hodnot v chybách.

        Returns:
            Pohlaví podle číselné identity pacienta.

        Raises:
            InvalidInputError: Neplatný pacient, pohlaví nebo opakovaná identita.
        """
        patients: dict[SubjectId, Sex] = {}
        for row in read_string_columns(self.path, ("subject_id", "gender")):
            sex = Sex.of_code(row["gender"])
            try:
                subject = int(row["subject_id"])
            except ValueError:
                subject = None
            if subject is None or sex is None:
                msg = "Tabulka patients má neplatného pacienta nebo pohlaví."
                raise InvalidInputError(msg) from None
            if subject in patients:
                msg = "Tabulka patients obsahuje opakovaného pacienta."
                raise InvalidInputError(msg) from None
            patients[subject] = sex
        return patients
