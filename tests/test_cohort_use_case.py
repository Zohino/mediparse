"""Use case materializace kohorty: kódy ze zdroje, štítky z domény, pravidlo DUA před zápisem."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

from mediparse.application.cohort import CohortMaterialization
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from tests.cohort_support import (
    CODES,
    EMPTY_COHORT,
    FEW_NEGATIVES,
    FEW_POSITIVES,
    make_counts,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping

    from mediparse.domain.cohort import CohortCounts
    from mediparse.domain.icd import RawCode


@dataclass
class _Selected:
    counts: CohortCounts
    events: list[str]

    def write(self) -> None:
        self.events.append("write")


@dataclass
class _Source:
    pairs: list[RawCode]
    counts: CohortCounts = field(default_factory=make_counts)
    selected: list[Mapping[RawCode, Diagnosis]] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    def codes(self) -> Iterable[RawCode]:
        return self.pairs

    @contextmanager
    def select(self, labels: Mapping[RawCode, Diagnosis]) -> Generator[_Selected]:
        self.selected.append(labels)
        self.events.append("open")
        try:
            yield _Selected(self.counts, self.events)
        finally:
            self.events.append("close")


def test_publishable_cohort_is_written_once_and_result_carries_counts() -> None:
    """Zdroj dostane mapování z domény, zapíše se jednou; výsledek nese agregáty i neplatné."""
    source = _Source([("10", "E119"), ("10", "E11.9"), ("10", "S72")])

    result = CohortMaterialization(source).run(CODES)

    assert source.selected == [{("10", "E119"): Diagnosis.DIABETES}]
    assert source.events == ["open", "write", "close"]
    assert result.counts == source.counts
    assert result.invalid_codes == 1


@pytest.mark.parametrize(
    "counts",
    [
        FEW_POSITIVES,
        FEW_NEGATIVES,
        EMPTY_COHORT,
    ],
    ids=["few-positives", "few-negatives", "empty"],
)
def test_unpublishable_cohort_is_refused_before_write_and_selection_closes(
    counts: CohortCounts,
) -> None:
    """Pravidlo DUA drží use case: odmítnutí zápis nezavolá a výběr se zavře."""
    source = _Source([("10", "E119")], counts)

    with pytest.raises(InvalidInputError):
        CohortMaterialization(source).run(CODES)

    assert source.events == ["open", "close"]
