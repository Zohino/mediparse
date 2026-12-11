"""Sdílený korpus modelových kroků s tabulkou, splitem a otiskem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.diagnostic_strip import DiagnosticStripTable
from mediparse.application.ports.experiment import InputCorpus, ModelCorpus
from mediparse.domain.run_manifest import DiagnosticStrip
from mediparse.infrastructure.code_fingerprint import code_key
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.infrastructure.split_table import ParquetSplitTable

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from mediparse.application.ports.experiment import PatientNoteTable
    from mediparse.entrypoints.model_corpus_paths import (
        ModelCorpusPaths,
    )


def model_corpus(
    paths: ModelCorpusPaths, *, strip_diagnostic_sections: bool, lemmatized: bool
) -> ModelCorpus:
    """Složí tabulku vstupu, strip, split a otisky kohorty i případných lemmat.

    Returns:
        Sdílený korpus modelového kroku.

    Raises:
        InvalidInputError: Kohorta chybí nebo lexikon není platný.
    """
    corpus = input_corpus(
        cohort=paths.cohort,
        lemmas=paths.lemmas,
        lemmatized=lemmatized,
        strip_diagnostic_sections=strip_diagnostic_sections,
        lexicon=paths.lexicon,
    )
    return ModelCorpus(
        table=corpus.table,
        strip=corpus.strip,
        split=ParquetSplitTable(paths.split),
        dataset_sha256=corpus.dataset_sha256,
        lemmas_sha256=corpus.lemmas_sha256,
    )


def input_corpus(
    *,
    cohort: Path,
    lemmas: Path,
    lexicon: Path,
    lemmatized: bool,
    strip_diagnostic_sections: bool,
) -> InputCorpus:
    """Složí vstupní tabulku se stripem a otisky použitých dat.

    Returns:
        Korpus bez splitu, s otiskem lemmat jen při jejich použití.
    """
    table, strip = model_input_table(
        cohort=cohort,
        lemmas=lemmas,
        lexicon=lexicon,
        lemmatized=lemmatized,
        strip_diagnostic_sections=strip_diagnostic_sections,
    )
    return InputCorpus(
        table=table,
        strip=strip,
        dataset_sha256=file_sha256(cohort),
        lemmas_sha256=file_sha256(lemmas) if lemmatized else None,
    )


def model_input_table(
    *,
    cohort: Path,
    lemmas: Path,
    lemmatized: bool,
    strip_diagnostic_sections: bool,
    lexicon: Path,
) -> tuple[PatientNoteTable, DiagnosticStrip | None]:
    """Složí tabulku zpráv pro trénink, inferenci i ladění a záznam stripu pro manifest.

    Trénink, ladění modelů i stupňů a inference používají stejné volby,
    aby klasifikovaly týž text.

    Args:
        cohort: Cesta k tabulce kohorty.
        lemmas: Cesta k lemmatizované tabulce kohorty.
        lemmatized: Přepínač čtení lemmat.
        strip_diagnostic_sections: Přepínač odstranění diagnostických sekcí.
        lexicon: Cesta k lexikonu diagnostických sekcí.

    Returns:
        Tabulka beze změny a ``None``, když přepínač stripu je vypnutý. Jinak tabulka bez
        diagnostických sekcí a záznam s jejich seřazenými klíči a otiskem lexikonu.
    """
    table = ParquetNoteTable(lemmas if lemmatized else cohort)
    if not strip_diagnostic_sections:
        return table, None
    sections = load_section_lexicon(lexicon)
    record = DiagnosticStrip(
        sections=tuple(sections.diagnostic_sections),
        lexicon_sha256=file_sha256(lexicon),
    )
    return DiagnosticStripTable(table, sections), record


def checkpoint_key(
    config: Path,
    corpus: ModelCorpusPaths,
    dataset_sha256: str,
    packages: Mapping[str, str],
    extra: Sequence[Path] = (),
) -> str:
    """Otiskne vstupy, kód a verze knihoven pro obnovu modelového kroku.

    Returns:
        Klíč rozpracovaného běhu.
    """
    return code_key([
        ("config", file_sha256(config).encode()),
        ("cohort", dataset_sha256.encode()),
        ("split", file_sha256(corpus.split).encode()),
        ("candidates", file_sha256(corpus.candidates).encode()),
        ("lexicon", file_sha256(corpus.lexicon).encode()),
        *((f"extra/{i}", file_sha256(path).encode()) for i, path in enumerate(extra)),
        *((f"packages/{name}", value.encode()) for name, value in packages.items()),
    ])


@dataclass(frozen=True)
class FileModelCorpora:
    """Skládání korpusu ze souborových cest."""

    paths: ModelCorpusPaths

    def load(self, *, strip_diagnostic_sections: bool, lemmatized: bool) -> ModelCorpus:
        """Složí korpus podle přepínačů lemmatized a strip_diagnostic_sections.

        Returns:
            Korpus a jeho provenance.
        """
        return model_corpus(
            self.paths,
            strip_diagnostic_sections=strip_diagnostic_sections,
            lemmatized=lemmatized,
        )


@dataclass(frozen=True)
class FileInputTables:
    """Vstupní tabulky inference se společnou volbou lemmatizace a stripu."""

    cohort: Path
    lemmas: Path
    lexicon: Path

    def load(self, *, strip_diagnostic_sections: bool, lemmatized: bool) -> InputCorpus:
        """Složí tabulku podle přepínačů lemmatized a strip_diagnostic_sections.

        Returns:
            Tabulka vstupního textu a její původ.
        """
        return input_corpus(
            cohort=self.cohort,
            lemmas=self.lemmas,
            lemmatized=lemmatized,
            lexicon=self.lexicon,
            strip_diagnostic_sections=strip_diagnostic_sections,
        )
