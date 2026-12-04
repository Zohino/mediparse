"""Syntetický korpus na disku: angličtina v ``en/<note_id>.txt``, čeština v ``cs.parquet`` (schéma kohorty), záznam auditu a provenance v kořeni."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ValidationError

from mediparse.domain.digest import fingerprint
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.infrastructure import repository_layout
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.json_file import write_model
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.synthetic.domain.corpus_audit import (
    AuditRecord,
    InvalidAuditRecordError,
)
from mediparse.synthetic.domain.corpus_provenance import (
    InvalidProvenanceRecordError,
    ProvenanceRecord,
)

if TYPE_CHECKING:
    from pathlib import Path

CORPUS_ROOT: Final = repository_layout.CORPUS_ROOT
CZECH_NAME: Final = repository_layout.CZECH_CORPUS.name
RECORD_NAME: Final = "audit.json"
PROVENANCE_NAME: Final = "provenance.json"
PLANS_NAME: Final = "plans.jsonl"
LABELS_NAME: Final = "labels.csv"
_ROOT_FILES: Final = frozenset({
    RECORD_NAME,
    PROVENANCE_NAME,
    PLANS_NAME,
    LABELS_NAME,
    CZECH_NAME,
})
_SUFFIX: Final = ".txt"


@dataclass(frozen=True)
class CorpusDirectory:
    """Korpus v adresáři; neexistující adresář je prázdný korpus."""

    root: Path

    def notes(self, language: Language) -> dict[str, str]:
        """Texty zpráv jednoho jazyka.

        Nepovolenou cestu v korpusu a zprávu, která nejde přečíst nebo není v UTF-8,
        odmítne jako InvalidInputError.

        Returns:
            Slovník note_id → text zprávy; jazyk bez zpráv dá prázdný slovník.
        """
        # Brána, audit i otisk musí odmítnout stejný strom i při čtení češtiny.
        paths = self._paths()
        if language is Language.CS:
            czech = self.root / CZECH_NAME
            return ParquetNoteTable(czech).texts(Language.CS) if czech.is_file() else {}
        return {path.stem: self._read(path) for path in paths}

    def note_path(self, note_id: str) -> Path:
        """Cesta ke zprávě; disk nečte.

        Returns:
            ``<kořen>/en/<note_id>.txt``, tedy soubor, který čte ``notes``.
        """
        return self.root / Language.EN.value / f"{note_id}{_SUFFIX}"

    def fingerprint(self) -> str | None:
        """Otisk zpráv tak, jak leží na disku; nepovolenou cestu v korpusu odmítne jako InvalidInputError.

        Returns:
            SHA-256 otisk, nebo None, když chybí anglické zprávy i český parquet.
        """
        paths = self._paths()
        czech = self.root / CZECH_NAME
        if czech.is_file():
            paths.append(czech)
        if not paths:
            return None
        return fingerprint((self._relative(path), path.read_bytes()) for path in paths)

    def audit_record(self) -> AuditRecord | None:
        """Záznam posledního auditu.

        Returns:
            Záznam auditu, nebo None, když chybí.

        Raises:
            InvalidAuditRecordError: Obsah záznamu neodpovídá schématu.
        """
        path = self.root / RECORD_NAME
        if not path.exists():
            return None
        try:
            return AuditRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError as error:
            raise InvalidAuditRecordError from error

    def audit_sha256(self) -> str:
        """Otisk souboru se záznamem auditu tak, jak leží na disku.

        Returns:
            SHA-256 otisk.
        """
        return file_sha256(self.root / RECORD_NAME)

    def save_record(self, record: AuditRecord) -> None:
        """Zapíše záznam auditu do kořene korpusu."""
        self._write(RECORD_NAME, record)

    def provenance_record(self) -> ProvenanceRecord | None:
        """Záznam provenance korpusu.

        Returns:
            Záznam provenance, nebo None, když chybí.

        Raises:
            InvalidProvenanceRecordError: Obsah záznamu neodpovídá schématu.
        """
        path = self.root / PROVENANCE_NAME
        if not path.exists():
            return None
        try:
            return ProvenanceRecord.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except ValidationError as error:
            raise InvalidProvenanceRecordError from error

    def save_provenance(self, record: ProvenanceRecord) -> None:
        """Zapíše záznam provenance do kořene korpusu."""
        self._write(PROVENANCE_NAME, record)

    def _write(self, name: str, record: BaseModel) -> None:
        write_model(self.root / name, record)

    def _paths(self) -> list[Path]:
        # Brána, audit i otisk musí odmítnout stejný strom; cizí soubory by jinak
        # odešly do image bez auditu.
        paths = sorted(self.root.rglob("*"))
        unexpected = [
            self._relative(path) for path in paths if not self._is_expected_path(path)
        ]
        if unexpected:
            msg = f"Korpus {self.root} obsahuje nepovolené cesty: {', '.join(unexpected)}."
            raise InvalidInputError(msg)
        return [path for path in paths if self._is_note(path)]

    def _is_expected_path(self, path: Path) -> bool:
        if path.parent == self.root:
            return (path.is_file() and path.name in _ROOT_FILES) or (
                path.is_dir() and path.name == Language.EN.value
            )
        return self._is_note(path)

    def _is_note(self, path: Path) -> bool:
        return (
            path.parent.parent == self.root
            and path.parent.name == Language.EN.value
            and path.is_file()
            and path.suffix == _SUFFIX
        )

    def _read(self, path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as error:
            msg = (
                f"Zpráva {self._relative(path)} nejde přečíst: {type(error).__name__}."
            )
            raise InvalidInputError(msg) from error

    def _relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()
