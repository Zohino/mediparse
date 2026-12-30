"""Společná kontrola původu extrakce a strukturované reference."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Mapping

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
