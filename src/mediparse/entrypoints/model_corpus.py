"""Sdílený korpus modelových kroků s tabulkou, splitem a otiskem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.diagnostic_strip import DiagnosticStripTable
from mediparse.application.lemmatized_corpus_lineage import LemmatizedCorpusLineage
from mediparse.application.ports.experiment import ModelCorpus, NoteCorpus
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.run_manifest import DiagnosticStrip
from mediparse.entrypoints.translated_corpus import verify_translation
from mediparse.infrastructure.code_fingerprint import code_key
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile, file_sha256
from mediparse.infrastructure.lemmatization_manifest_file import (
    load_lemmatization_manifest,
)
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
    paths: ModelCorpusPaths,
    *,
    language: Language,
    strip_diagnostic_sections: bool,
    lemmatized: bool,
) -> ModelCorpus:
    """Složí tabulku vstupu, strip, split a otisky kohorty i případných lemmat.

    Returns:
        Sdílený korpus modelového kroku.

    Raises:
        InvalidInputError: Kohorta, lexikon nebo provenance překladu a lemmat nejsou platné.
    """
    verify_translation(paths.cohort, paths.translation, language)
    if language is Language.CS and lemmatized:
        if paths.lemmatization is None:
            msg = "Česká lemmata nemají manifest lemmatizace."
            raise InvalidInputError(msg)
        LemmatizedCorpusLineage(
            manifest=LoadedFile(paths.lemmatization, load_lemmatization_manifest),
            language=language,
            cohort=FileArtifact(paths.cohort),
            lemmas=FileArtifact(paths.lemmas),
        ).run()
    corpus = note_corpus(
        cohort=paths.cohort,
        lemmas=paths.lemmas,
        lemmatized=lemmatized,
        strip_diagnostic_sections=strip_diagnostic_sections,
        lexicon=paths.lexicon,
    )
    return ModelCorpus(**vars(corpus), split=ParquetSplitTable(paths.split))


def note_corpus(
    *,
    cohort: Path,
    lemmas: Path,
    lexicon: Path,
    lemmatized: bool,
    strip_diagnostic_sections: bool,
) -> NoteCorpus:
    """Složí vstupní tabulku se stripem a otisky použitých dat.

    Returns:
        Korpus bez splitu, s otiskem lemmat jen při jejich použití.
    """
    table: PatientNoteTable = ParquetNoteTable(lemmas if lemmatized else cohort)
    strip = None
    if strip_diagnostic_sections:
        sections = load_section_lexicon(lexicon)
        strip = DiagnosticStrip(
            sections=tuple(sections.diagnostic_sections),
            lexicon_sha256=file_sha256(lexicon),
        )
        table = DiagnosticStripTable(table, sections)
    return NoteCorpus(
        table=table,
        strip=strip,
        dataset_sha256=file_sha256(cohort),
        lemmas_sha256=file_sha256(lemmas) if lemmatized else None,
    )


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

    def load(
        self, *, language: Language, strip_diagnostic_sections: bool, lemmatized: bool
    ) -> ModelCorpus:
        """Složí korpus podle language, lemmatized a strip_diagnostic_sections.

        Returns:
            Korpus a jeho provenance.
        """
        return model_corpus(
            self.paths,
            language=language,
            strip_diagnostic_sections=strip_diagnostic_sections,
            lemmatized=lemmatized,
        )


@dataclass(frozen=True)
class FileInputTables:
    """Vstupní tabulky inference se společnou volbou lemmatizace a stripu."""

    cohort: Path
    lemmas: Path
    lexicon: Path

    def load(self, *, strip_diagnostic_sections: bool, lemmatized: bool) -> NoteCorpus:
        """Složí tabulku podle přepínačů lemmatized a strip_diagnostic_sections.

        Returns:
            Tabulka vstupního textu a její původ.
        """
        return note_corpus(
            cohort=self.cohort,
            lemmas=self.lemmas,
            lemmatized=lemmatized,
            lexicon=self.lexicon,
            strip_diagnostic_sections=strip_diagnostic_sections,
        )
