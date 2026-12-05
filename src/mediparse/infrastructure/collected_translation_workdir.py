"""Pracovní adresář překladu po sběru korpusu včetně karantény."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import NonNegativeInt, TypeAdapter, ValidationError

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_corpus import PlannedNote, PlannedPart
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.translation_workdir import (
    DEFECTS_NAME,
    QUARANTINE_NAME,
    TranslationRequest,
    note_parts,
    outputs_sha256,
    read_batches,
    read_plan,
    read_runs,
    requests_sha256,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mediparse.domain.translation_plan import PlanHeader
    from mediparse.domain.translation_run import TranslationBatch, TranslationRunLine


class _CorpusRequest(TranslationRequest):
    markers: NonNegativeInt


@dataclass(frozen=True)
class CollectedTranslationWorkdir:
    """Čtení plánu, výstupů, běhů a vad sebraného překladu."""

    root: Path

    def header(self) -> PlanHeader:
        """Načte nastavení plánu.

        Returns:
            Hlavička bez požadavků.
        """
        header, _ = read_plan(self.root, _CorpusRequest)
        return header

    def notes(self) -> Iterator[PlannedNote]:
        """Páruje plán s výstupy po zprávách.

        Yields:
            Zprávy plánu s přeloženými částmi.
        """
        _, requests = read_plan(self.root, _CorpusRequest)
        for group, outputs in note_parts(self.root, requests):
            yield PlannedNote(
                group[0].note_id,
                group[0].source_sha256,
                tuple(
                    PlannedPart(output.text, request.markers, output.run)
                    for request, output in zip(group, outputs, strict=True)
                ),
            )

    def quarantine(self) -> dict[str, dict[str, list[str]]]:
        """Načte seznam vad bez zveřejnění klíčů při chybě schématu.

        Returns:
            Vady zpráv a jejich částí.

        Raises:
            InvalidInputError: Soubor chybí, nelze ho přečíst nebo má jiné schéma.
        """
        path = self.root / QUARANTINE_NAME / DEFECTS_NAME
        adapter = TypeAdapter(dict[str, dict[str, list[str]]])

        def parse(text: str) -> dict[str, dict[str, list[str]]]:
            try:
                return adapter.validate_json(text, strict=True)
            except ValidationError:
                # Loc validační chyby nese note_id, které obsahuje identifikátor pacienta.
                msg = f"Soubor {path} neodpovídá schématu."
                raise InvalidInputError(msg) from None

        return parse_file(path, parse)

    def runs(self) -> tuple[TranslationRunLine, ...]:
        """Načte všechny běhy.

        Returns:
            Běhy ze základu i shardů.
        """
        return read_runs(self.root)

    def batches(self) -> tuple[TranslationBatch, ...]:
        """Načte všechny dávky.

        Returns:
            Měření ze základu i shardů.
        """
        return read_batches(self.root)

    def requests_sha256(self) -> str:
        """Spočítá otisk plánu.

        Returns:
            SHA-256 souboru.
        """
        return requests_sha256(self.root)

    def outputs_sha256(self) -> str:
        """Spočítá otisk všech souborů výstupů.

        Returns:
            SHA-256 seznamu souborů.
        """
        return outputs_sha256(self.root)
