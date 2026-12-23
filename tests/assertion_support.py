"""Zápis výhradně vymyšlených CSV pro měření asertace."""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING

from mediparse.domain.bootstrap import BootstrapPlan
from mediparse.infrastructure.ext_notes import ExtNotesConfig
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.json_file import write_model
from mediparse.infrastructure.mimic_tables import MimicTable

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


def write_ext_notes(
    directory: Path,
    notes: Sequence[Mapping[str, object]],
    labels: Sequence[Mapping[str, object]],
) -> ExtNotesConfig:
    """Zapíše CSV a konfiguraci s odpovídajícími otisky.

    Returns:
        Konfigurace vymyšleného korpusu.
    """
    for name, rows in (("notes", notes), ("labels", labels)):
        with (directory / f"{name}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    config = ExtNotesConfig(
        seed=0,
        bootstrap=BootstrapPlan(resamples=2000, confidence=0.95, seed=0),
        notes=MimicTable(
            url="https://example.org/notes.csv",
            sha256=file_sha256(directory / "notes.csv"),
        ),
        labels=MimicTable(
            url="https://example.org/labels.csv",
            sha256=file_sha256(directory / "labels.csv"),
        ),
    )
    write_model(directory / "ext_notes.json", config)
    return config
