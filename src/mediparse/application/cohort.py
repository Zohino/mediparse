"""Use case materializace kohorty: štítky pětice odlišným kódům a zápis kohorty zdrojem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.cohort import ensure_publishable, label_codes

if TYPE_CHECKING:
    from mediparse.application.ports.corpus import CohortSource
    from mediparse.domain.cohort import CohortCounts
    from mediparse.domain.icd import DiagnosisCodes


@dataclass(frozen=True)
class CohortResult:
    """Agregáty zapsané kohorty a počet neplatných dvojic kódu."""

    counts: CohortCounts
    invalid_codes: int


@dataclass(frozen=True)
class CohortMaterialization:
    """Přiřadí diagnózy kódům, ověří práh kohorty (``MIN_CELL``) nad výběrem a nechá zdroj zapsat kohortu."""

    source: CohortSource

    def run(self, codes: DiagnosisCodes) -> CohortResult:
        """Zapíše kohortu, která splňuje práh kohorty (``MIN_CELL``).

        Kohortu, kterou pravidlo odmítne, nezapíše; ``InvalidInputError``
        z kontroly prahu kohorty i ze zdroje projde ven.

        Args:
            codes: Config diagnóz, podle něhož se kódům přiřadí štítky pětice.

        Returns:
            Agregáty kohorty a počet neplatných dvojic.
        """
        labelled = label_codes(self.source.codes(), codes)
        with self.source.select(labelled.diagnoses) as selected:
            counts = selected.counts
            ensure_publishable(counts)
            selected.write()
        return CohortResult(counts=counts, invalid_codes=labelled.invalid)
