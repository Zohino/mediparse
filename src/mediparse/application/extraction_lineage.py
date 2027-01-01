"""Společná kontrola původu extrakce a strukturované reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_slots import RULES_METHOD
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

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


@dataclass(frozen=True)
class VerifiedExtraction[C]:
    """Ověřené manifesty, otisky a načtená konfigurace cest extrakce."""

    manifests: Mapping[str, SlotManifest]
    reference: ReferenceManifest
    reference_sha256: str
    slots_sha256: dict[str, str]
    configs_sha256: dict[str, str]
    configuration: C

    @property
    def rules(self) -> SlotManifest:
        """Vrátí manifest povinné cesty pravidel.

        Returns:
            Pravidla se společným původem.
        """
        return self.manifests[RULES_METHOD]


def verified_extraction[C](
    *,
    methods: Mapping[str, MethodSlots],
    reference: Artifact,
    reference_manifest: LoadedInput[ReferenceManifest],
    load_configuration: Callable[[], C],
    config_digests: Callable[[C], dict[str, str]],
) -> VerifiedExtraction[C]:
    """Načte a ověří vstupy v původním pořadí kontrol evaluace.

    Returns:
        Manifesty a konfigurace se společným původem.

    Raises:
        InvalidInputError: Chybí pravidla nebo nesouhlasí původ.
    """
    manifests = {
        method: inputs.manifest.read().value for method, inputs in methods.items()
    }
    if RULES_METHOD not in manifests:
        msg = "Chybí cesta rules."
        raise InvalidInputError(msg)
    rules = manifests[RULES_METHOD]
    reference_value = reference_manifest.read().value
    reference_sha256 = reference.sha256()
    configuration = load_configuration()
    digests = {method: inputs.slots.sha256() for method, inputs in methods.items()}
    configs = config_digests(configuration)
    for method, slots in manifests.items():
        slots.ensure_method(method)
        ensure_extraction_lineage(
            slots=slots,
            slots_sha256=digests[method],
            reference=reference_value,
            reference_sha256=reference_sha256,
            configs=configs,
        )
        ensure_lineage(
            slots,
            {"configs_sha256": rules.configs_sha256},
            subject=f"Manifest cesty {method} neodpovídá evaluaci",
        )
    return VerifiedExtraction(
        manifests, reference_value, reference_sha256, digests, configs, configuration
    )
