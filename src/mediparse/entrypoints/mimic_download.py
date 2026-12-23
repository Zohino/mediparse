"""Vstupní bod stahování MIMIC pro Snakemake: tabulky z configu po validaci mediparse."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.mimic_table import table_name
from mediparse.infrastructure.ext_notes import EXT_NOTES_PATH, load_ext_notes_config
from mediparse.infrastructure.mimic_tables import TABLES_PATH, load_mimic_tables

if TYPE_CHECKING:
    from mediparse.infrastructure.mimic_tables import MimicTable


def mimic_tables() -> dict[str, MimicTable]:
    """Tabulky ke stažení, které pravidla Snakemake rozbalí na cíle.

    Returns:
        Slovník jméno souboru → tabulka s adresou a otiskem.
    """
    return load_mimic_tables(TABLES_PATH)


def mimic_table_files() -> dict[str, str]:
    """Stažené soubory pod jménem tabulky, kterým pravidla převodu pojmenují parquet.

    Returns:
        Slovník jméno tabulky → jméno souboru, v pořadí configu.
    """
    return {table_name(file): file for file in mimic_tables()}


def ext_notes_files() -> dict[str, MimicTable]:
    """Vrátí soubory externí sady pro společné stahovací pravidlo.

    Returns:
        Relativní cesty souborů a jejich adresy s otisky.
    """
    config = load_ext_notes_config(EXT_NOTES_PATH)
    return {"ext-notes/notes.csv": config.notes, "ext-notes/labels.csv": config.labels}
