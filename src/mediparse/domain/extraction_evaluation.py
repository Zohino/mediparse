"""Soulad extrakčních cest s tabulkami a jejich společné nálezy."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from itertools import product
from typing import TYPE_CHECKING, Final, NamedTuple

from pydantic import BaseModel, ConfigDict

from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.extraction_scope import EntityScope

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from mediparse.domain.extraction_entity import Entity
    from mediparse.domain.extraction_scope import ExtractionCategories

RULES_METHOD: Final = "rules"


class CodingEra(StrEnum):
    """Období podle verzí diagnostických kódů hospitalizace."""

    ICD9 = "icd9"
    ICD10 = "icd10"
    OTHER = "other"


class StatusScope(StrEnum):
    """Stavy zmínek zahrnuté do metriky."""

    COUNTED = "counted"
    AFFIRMED = "affirmed"


class PairCount(NamedTuple):
    """Počet dvojic se stejnou entitou, obdobím a nálezy cest."""

    category: str
    entity: Entity
    era: CodingEra
    found: frozenset[str]
    affirmed: frozenset[str]
    coded: bool
    pairs: int


@dataclass(frozen=True)
class Agreement:
    """Počty nálezů, reference a jejich průniku s odvozenými metrikami."""

    text: int = 0
    table: int = 0
    both: int = 0

    def __add__(self, other: Agreement) -> Agreement:
        """Sečte počty nezávislých skupin dvojic.

        Returns:
            Nové počty pro společný souhrn.
        """
        return Agreement(
            text=self.text + other.text,
            table=self.table + other.table,
            both=self.both + other.both,
        )

    @property
    def precision(self) -> float | None:
        """Vrátí podíl nálezů s referencí, pokud jsou nálezy."""
        return self.both / self.text if self.text else None

    @property
    def recall(self) -> float | None:
        """Vrátí podíl reference zachycené v textu, pokud reference existuje."""
        return self.both / self.table if self.table else None

    @property
    def f1(self) -> float | None:
        """Vrátí harmonický průměr při nenulovém součtu jmenovatelů."""
        return (
            2 * self.both / (self.text + self.table) if self.text + self.table else None
        )


@dataclass(frozen=True)
class EntityAgreement:
    """Soulad jedné entity pro cestu, stavy a období."""

    method: str
    statuses: StatusScope
    era: CodingEra | None
    category: str
    entity: Entity
    selected: bool
    agreement: Agreement


@dataclass(frozen=True)
class CategoryAgreement:
    """Mikroagregace dvojic v kategorii a rozsahu entit."""

    method: str
    statuses: StatusScope
    era: CodingEra | None
    scope: EntityScope
    category: str
    agreement: Agreement


@dataclass(frozen=True)
class Overlap:
    """Neprázdná skupina dvojic podle společných nálezů cest."""

    scope: EntityScope
    category: str
    methods: tuple[str, ...]
    coded: bool | None
    pairs: int


class ExtractionEvaluationManifest(BaseModel):
    """Provenance veřejných tabulek evaluace bez identifikátorů zpráv."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    summary_sha256: Sha256
    entities_sha256: Sha256
    overlaps_sha256: Sha256
    slots_sha256: dict[str, Sha256]
    reference_sha256: Sha256
    cohort_sha256: Sha256
    discharge_sha256: Sha256
    diagnoses_icd_sha256: Sha256
    configs_sha256: dict[str, Sha256]
    notes: int
    environment: Environment


def entity_agreements(
    pairs: Sequence[PairCount],
    methods: Sequence[str],
    candidates: Collection[Entity],
    categories: ExtractionCategories,
    selected: Collection[Entity],
) -> list[EntityAgreement]:
    """Sečte dvojice a doplní nulové entity ověřovaných kategorií.

    Returns:
        Všechny cesty, stavy a období včetně souhrnu celé kohorty.
    """
    counts = defaultdict(Agreement)
    verified = frozenset(categories.verified.values())
    for pair in pairs:
        if pair.category not in verified:
            continue
        eras = (None,) if pair.era is CodingEra.OTHER else (None, pair.era)
        for method, statuses, era in product(methods, StatusScope, eras):
            found = method in (
                pair.found if statuses is StatusScope.COUNTED else pair.affirmed
            )
            counts[method, statuses, era, pair.category, pair.entity] += Agreement(
                text=pair.pairs * found,
                table=pair.pairs * pair.coded,
                both=pair.pairs * (found and pair.coded),
            )
    candidates = set(candidates) | {
        pair.entity for pair in pairs if pair.category in verified
    }
    result = []
    for method, statuses, era, entity in product(
        methods,
        StatusScope,
        (None, CodingEra.ICD9, CodingEra.ICD10),
        sorted(candidates),
    ):
        category = categories.verified[entity.entity_class]
        result.append(
            EntityAgreement(
                method,
                statuses,
                era,
                category,
                entity,
                entity in selected,
                counts[method, statuses, era, category, entity],
            )
        )
    return result


def summarize_agreements(
    entities: Sequence[EntityAgreement],
) -> list[CategoryAgreement]:
    """Sečte počty entit, bez průměrování jejich metrik.

    Returns:
        Souhrny kandidátů a vybraných entit v každé kategorii.
    """
    counts = defaultdict(Agreement)
    for row in entities:
        for scope in EntityScope:
            counts[row.method, row.statuses, row.era, scope, row.category] += (
                row.agreement
                if scope is EntityScope.CANDIDATES or row.selected
                else Agreement()
            )
    return [
        CategoryAgreement(*key, agreement=agreement)
        for key, agreement in counts.items()
    ]


def method_overlaps(
    pairs: Sequence[PairCount],
    methods: Sequence[str],
    categories: ExtractionCategories,
    selected: Collection[Entity],
) -> list[Overlap]:
    """Rozdělí dvojice do disjunktních průniků všech cest.

    Returns:
        Jen neprázdné skupiny; kategorie bez reference berou všechny entity.
    """
    counts: Counter[tuple[EntityScope, str, tuple[str, ...], bool | None]] = Counter()
    for pair in pairs:
        verified = categories.categories[pair.category].reference is not None
        found = tuple(method for method in methods if method in pair.found)
        for scope in EntityScope:
            if (
                scope is EntityScope.SELECTED
                and verified
                and pair.entity not in selected
            ):
                continue
            counts[scope, pair.category, found, pair.coded if verified else None] += (
                pair.pairs
            )
    return [Overlap(*key, count) for key, count in sorted(counts.items()) if count]
