"""Use case provenance: k auditovanému korpusu zapíše, čím a podle čeho vznikl.

Provenance vzniká až po čistém auditu a váže se na něj otiskem záznamu auditu.
Soulad korpusu s auditem posuzuje brána; korpus, který jí neprojde, provenance
nedostane.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.synthetic.application.corpus_gate import audit_violations
from mediparse.synthetic.domain.corpus_provenance import (
    Generation,
    ProvenanceRecord,
    prompts_sha256,
)

if TYPE_CHECKING:
    from datetime import date

    from mediparse.application.ports.provenance import LoadedInput
    from mediparse.synthetic.application.ports.corpus import (
        AuditedCorpus,
        PlanSource,
        ProvenanceCorpus,
    )
    from mediparse.synthetic.domain.corpus_audit import AuditPin
    from mediparse.synthetic.domain.synthetic_plan import SamplerConfig


@dataclass(frozen=True)
class ProvenanceWritten:
    """Záznam provenance je uložený."""


@dataclass(frozen=True)
class ProvenanceRefused:
    """Provenance nevznikla; důvod je určený člověku."""

    reason: str


type ProvenanceOutcome = ProvenanceWritten | ProvenanceRefused


@dataclass(frozen=True)
class CorpusProvenance:
    """Provenance syntetického korpusu, který prošel auditem proti připnuté referenci."""

    corpus: ProvenanceCorpus
    plans: PlanSource
    sampler_config: LoadedInput[SamplerConfig]
    template: str

    def run(
        self,
        pin: AuditPin,
        *,
        model: str,
        claude_code_version: str,
        generated_on: date,
        specification_commit: str,
    ) -> ProvenanceOutcome:
        """Ověří, že korpus odpovídá svému auditu, a zapíše provenance s otiskem záznamu auditu.

        Generaci složí z hodnoty a otisku právě načteného configu vzorkovače,
        z plánů, šablony a argumentů. Čtení vstupů předchází kontrole auditu.

        Returns:
            Zápis záznamu, nebo odmítnutí s důvodem.

        Raises:
            InvalidInputError: Config nebo plány nejdou načíst; chyba čtení
                projde k volajícímu před kontrolou auditu.
        """
        loaded = self.sampler_config.read()
        generation = Generation(
            seed=loaded.value.seed,
            sampler_config_sha256=loaded.sha256,
            prompts_sha256=prompts_sha256(
                self.template, self.plans.load(), loaded.value
            ),
            model=model,
            claude_code_version=claude_code_version,
            generated_on=generated_on,
            specification_commit=specification_commit,
        )
        refusal = audit_refusal(self.corpus, pin)
        if refusal is not None:
            return refusal
        self.corpus.save_provenance(
            ProvenanceRecord(
                generation=generation, audit_sha256=self.corpus.audit_sha256()
            )
        )
        return ProvenanceWritten()


def audit_refusal(corpus: AuditedCorpus, pin: AuditPin) -> ProvenanceRefused | None:
    """Odmítnutí provenance pro korpus bez zpráv nebo bez čistého auditu.

    Returns:
        Odmítnutí s důvodem, nebo None, když korpus odpovídá svému auditu.
    """
    fingerprint = corpus.fingerprint()
    if fingerprint is None:
        return ProvenanceRefused("Korpus neobsahuje žádnou zprávu.")
    violations = audit_violations(corpus, fingerprint, pin)
    if violations:
        return ProvenanceRefused(" ".join(violations))
    return None
