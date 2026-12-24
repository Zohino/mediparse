"""Měření extrakce pohlaví proti referenci pacientů po zprávách."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_sex import SexExtractionManifest, sex_agreement, sex_in_note

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.application.ports.corpus import NoteStream
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
        TableSources,
    )
    from mediparse.domain.identity import SubjectId
    from mediparse.domain.section_headers import SectionLexicon
    from mediparse.domain.sex import Sex

logger = logging.getLogger(__name__)


class PatientSexes(Protocol):
    """Reference pohlaví jednotlivých pacientů."""

    def read(self) -> Mapping[SubjectId, Sex]:
        """Vrátí jedinečné pacienty s platným pohlavím."""


@dataclass(frozen=True, kw_only=True)
class SexExtractionRun:
    """Ověření vstupů a zápis veřejného souhrnu souladu pohlaví."""

    lexicon: LoadedInput[SectionLexicon]
    notes: NoteStream
    patients: PatientSexes
    cohort: Artifact
    tables: TableSources
    environment: EnvironmentSource
    manifest: ManifestSink[SexExtractionManifest]

    def run(self) -> None:
        """Spočte soulad pro všechny zprávy bez ukládání řádkových dat.

        Raises:
            InvalidInputError: Pacient zprávy chybí v referenci.
        """
        lexicon = self.lexicon.read()
        cohort_hash = self.cohort.sha256()
        sources = self.tables.read()
        environment = self.environment.capture()
        patients = self.patients.read()
        pairs: Counter[tuple[Sex, Sex | None]] = Counter()
        for note in self.notes.stream():
            if note.subject_id not in patients:
                msg = "Pacient zprávy chybí v tabulce patients."
                raise InvalidInputError(msg)
            pairs[patients[note.subject_id], sex_in_note(note.text, lexicon.value)] += 1
        agreement = sex_agreement(pairs)
        self.manifest.write(
            SexExtractionManifest(
                cohort_sha256=cohort_hash,
                lexicon_sha256=lexicon.sha256,
                sources=dict(sources),
                environment=environment,
                agreement=agreement,
            )
        )
        logger.info(
            "Extrakce pohlaví: %d zpráv, přesnost %s, nenalezených %d.",
            agreement.notes,
            agreement.accuracy,
            sum(counts.missing for counts in agreement.counts.values()),
        )
