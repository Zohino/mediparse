"""Use case materializace splitu: rozdělení do částí a uložení pro všechny kroky."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.split import SharedSplit, Split, ensure_enough_patients, strata

if TYPE_CHECKING:
    from mediparse.application.ports.experiment import InputTable, PatientPartitioner
    from mediparse.application.ports.provenance import Artifact, LoadedInput
    from mediparse.domain.split import SplitConfig

logger = logging.getLogger(__name__)


class SplitSink(Protocol):
    """Místo, kam se split uloží, aby ho další kroky četly."""

    def write(self, shared: SharedSplit) -> None:
        """Uloží split s jeho parametry."""


@dataclass(frozen=True)
class SplitMaterialization:
    """Spočte split pacientů jednou a uloží ho jako sdílený artefakt."""

    table: InputTable
    partitioner: PatientPartitioner
    sink: SplitSink

    config: LoadedInput[SplitConfig]
    output: Artifact

    def run(self) -> SharedSplit:
        """Vyčlení vývojovou část vedle foldů evaluace a sdílený split zapíše.

        Returns:
            Zapsaný split s configem.
        """
        config = self.config.read().value
        notes = self.table.read()
        subjects = [note.subject_id for note in notes]
        parts = config.folds + 1
        ensure_enough_patients(subjects, parts)
        partition = self.partitioner.partition(
            subjects, strata(notes, parts), parts, config.seed
        )
        shared = SharedSplit(config, Split.from_parts(partition))
        self.sink.write(shared)
        logger.info(
            "Split do %d foldů, pacientů na fold: %s, vývojových pacientů: %d, uložen do %s.",
            shared.config.folds,
            [len(subjects) for subjects in shared.split.folds],
            len(shared.split.development),
            self.output.source,
        )
        return shared
