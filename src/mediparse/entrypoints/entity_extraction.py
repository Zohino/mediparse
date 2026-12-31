"""Vstupní bod extrakce entit z anglické kohorty."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.application.entity_extraction import (
    EntityExtractionRun,
    LinkedModelMentions,
    RuleMentions,
    TaggedMentions,
)
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.model_mentions import MentionManifest
from mediparse.domain.note_slots import SlotRules
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.extraction_config import (
    load_entity_selection,
    load_extraction_categories,
)
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from mediparse.infrastructure.input_file import parse_config_file
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_mentions_table import ParquetNoteMentions
from mediparse.infrastructure.note_slots_table import ParquetNoteSlots
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.infrastructure.source_revision import revision_source

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision


EXTRACTION_PACKAGES: Final = ("python", "pyarrow", "pydantic")


@dataclass(frozen=True, kw_only=True)
class ExtractionConfigPaths:
    """Soubory pravidel společné všem cestám extrakce."""

    terms: Path
    candidates: Path
    lexicon: Path
    categories: Path
    selection: Path
    assertion: Path


@dataclass(frozen=True, kw_only=True)
class EntityExtractionPaths(ExtractionConfigPaths):
    """Vstupy a výstupy extrakce s volitelnými nálezy modelu."""

    cohort: Path
    slots: Path
    manifest: Path
    mentions: Path | None = None
    mentions_manifest: Path | None = None


def main(*, paths: EntityExtractionPaths, log: Path) -> ExitCode:
    """Nastaví log a spustí extrakci.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        paths=paths,
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run(
    *,
    paths: EntityExtractionPaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k datům a složí pravidla i adaptéry.

    Returns:
        OK po zápisu; REFUSED pro neplatný vstup.

    Raises:
        InvalidInputError: Nálezy a jejich manifest nebyly předány společně.
    """
    if (paths.mentions is None) != (paths.mentions_manifest is None):
        msg = "Nálezy a jejich manifest musí být předány společně."
        raise InvalidInputError(msg)
    check_inputs_access(
        environ,
        (paths.cohort, *((paths.mentions,) if paths.mentions is not None else ())),
    )
    rules = load_slot_rules(paths)
    texts = ParquetNoteTexts(paths.cohort)
    search = GazetteerSearch(rules.gazetteer)
    EntityExtractionRun(
        rules=rules,
        source=RuleMentions(texts, search)
        if paths.mentions is None
        else LinkedModelMentions(
            texts,
            ParquetNoteMentions(paths.mentions),
            search,
        ),
        tagged=tagged_mentions(paths.mentions, paths.mentions_manifest)
        if paths.mentions is not None and paths.mentions_manifest is not None
        else None,
        configs=config_artifacts(paths),
        cohort=FileArtifact(paths.cohort),
        environment=InstalledEnvironment(EXTRACTION_PACKAGES, revision),
        sink=ParquetNoteSlots(paths.slots),
        slots=FileArtifact(paths.slots),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK


def load_slot_rules(paths: ExtractionConfigPaths) -> SlotRules:
    """Načte pravidla převodu zmínek na entity.

    Returns:
        Pravidla se slovníkem a asercí.
    """
    gazetteer = load_gazetteer(paths.terms, paths.candidates)
    lexicon = load_section_lexicon(paths.lexicon)
    return SlotRules(
        gazetteer=gazetteer,
        lexicon=lexicon,
        categories=load_extraction_categories(paths.categories, lexicon),
        selection=load_entity_selection(paths.selection),
        assertion=load_assertion_rules(paths.assertion),
    )


def config_artifacts(paths: ExtractionConfigPaths) -> dict[str, FileArtifact]:
    """Pojmenuje soubory pravidel pro společné ověření původu.

    Returns:
        Artefakty se stejnými klíči jako manifest extrakce.
    """
    return {
        field.name: FileArtifact(getattr(paths, field.name))
        for field in fields(ExtractionConfigPaths)
    }


def tagged_mentions(mentions: Path, manifest: Path) -> TaggedMentions:
    """Složí soubor nálezů s loaderem manifestu.

    Returns:
        Nálezy s ověřitelným původem.
    """
    return TaggedMentions(
        FileArtifact(mentions),
        LoadedFile(
            manifest,
            lambda path: parse_config_file(path, MentionManifest.model_validate_json),
        ),
    )
