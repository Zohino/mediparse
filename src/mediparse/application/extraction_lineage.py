"""Společná kontrola původu extrakce a strukturované reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_slots import RULES_METHOD
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.application.ports.provenance import Artifact, LoadedInput
    from mediparse.domain.extraction_reference import ReferenceManifest
    from mediparse.domain.note_slots import SlotManifest


def ensure_extraction_lineage(
    *,
    slots: SlotManifest,
    slots_sha256: str,
    reference: ReferenceManifest,
    reference_sha256: str,
    configs: Mapping[str, str],
) -> None:
    """Odmítne vstupy bez společného původu a odpovídajících otisků."""
    ensure_lineage(
        slots,
        {
            "slots_sha256": slots_sha256,
            "configs_sha256": {
                **slots.configs_sha256,
                **configs,
            },
        },
        subject="Manifest entit z textu neodpovídá vstupům",
    )
    ensure_lineage(
        reference,
        {
            "reference_sha256": reference_sha256,
            "cohort_sha256": slots.cohort_sha256,
            "terms_sha256": slots.configs_sha256.get("terms"),
            "candidates_sha256": slots.configs_sha256.get("candidates"),
        },
        subject="Manifest reference neodpovídá entitám z textu",
    )


@dataclass(frozen=True)
class MethodSlots:
    """Tabulka jedné cesty se svým manifestem."""

    slots: Artifact
    manifest: LoadedInput[SlotManifest]


def ensure_method_lineage(
    manifests: Mapping[str, SlotManifest],
    digests: Mapping[str, str],
    reference: ReferenceManifest,
    reference_sha256: str,
    configs: Mapping[str, str],
) -> SlotManifest:
    """Ověří společný původ cest a reference.

    Returns:
        Manifest pravidel jako společný zdroj původu.

    Raises:
        InvalidInputError: Chybí pravidla nebo nesouhlasí původ.
    """
    rules = rules_manifest(manifests)
    for method, slots in manifests.items():
        slots.ensure_method(method)
        ensure_extraction_lineage(
            slots=slots,
            slots_sha256=digests[method],
            reference=reference,
            reference_sha256=reference_sha256,
            configs=configs,
        )
        ensure_lineage(
            slots,
            {"configs_sha256": rules.configs_sha256},
            subject=f"Manifest cesty {method} neodpovídá evaluaci",
        )
    return rules


def rules_manifest(manifests: Mapping[str, SlotManifest]) -> SlotManifest:
    """Vyžádá cestu pravidel před dalšími kontrolami vstupů.

    Returns:
        Manifest pravidel.

    Raises:
        InvalidInputError: Pravidla mezi cestami chybí.
    """
    if RULES_METHOD not in manifests:
        msg = "Chybí cesta rules."
        raise InvalidInputError(msg)
    return manifests[RULES_METHOD]
