"""Extrakce pohlaví z preambule a souhrn souladu se strukturovanou referencí."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.mimic_table import TableProvenance
from mediparse.domain.section_headers import (
    SectionLexicon,
    find_section_headers,
    preamble_values,
)
from mediparse.domain.sex import Sex

if TYPE_CHECKING:
    from collections import Counter


def sex_in_note(text: str, lexicon: SectionLexicon) -> Sex | None:
    """Přečte první pole Sex před první rozpoznanou sekcí.

    V těle zprávy uvádí „Sex:“ sexuální anamnézu, ne pohlaví pacienta.

    Returns:
        Pohlaví při přesné hodnotě F nebo M, jinak None.
    """
    headers = find_section_headers(text, lexicon)
    preamble = text[: headers[0].start] if headers else text
    return Sex.of_code(preamble_values(preamble, lexicon.preamble).get("Sex", ""))


class ExtractedCounts(BaseModel):
    """Počty nálezů obou pohlaví a chybějících hodnot."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    female: int
    male: int
    missing: int


class SexAgreement(BaseModel):
    """Tabulka souladu po zprávách, přesnost a podíl většinové reference."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    notes: int
    counts: dict[Sex, ExtractedCounts]
    accuracy: float
    majority_share: float


def sex_agreement(pairs: Counter[tuple[Sex, Sex | None]]) -> SexAgreement:
    """Spočte soulad včetně nenalezených hodnot ve jmenovateli.

    Returns:
        Přesné počty a podíly za celou neprázdnou kohortu.
    """
    notes = pairs.total()
    counts = {
        sex: ExtractedCounts(
            female=pairs[sex, Sex.FEMALE],
            male=pairs[sex, Sex.MALE],
            missing=pairs[sex, None],
        )
        for sex in Sex
    }
    return SexAgreement(
        notes=notes,
        counts=counts,
        accuracy=sum(pairs[sex, sex] for sex in Sex) / notes,
        majority_share=max(
            row.female + row.male + row.missing for row in counts.values()
        )
        / notes,
    )


class SexExtractionManifest(BaseModel):
    """Otisky vstupů, provenance, prostředí a veřejné agregáty extrakce."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    cohort_sha256: Sha256
    lexicon_sha256: Sha256
    sources: dict[str, TableProvenance]
    environment: Environment
    agreement: SexAgreement
