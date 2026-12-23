"""Cesty k souborům repa na jednom místě, sdílená data testů a fakes."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.digest import Loaded
from mediparse.domain.environment import SourceRevision
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.note import subject_of
from mediparse.domain.synthetic_marker import SyntheticMarker
from mediparse.domain.translation_plan import Decoding, PlanHeader
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths
from mediparse.infrastructure.assertion_rules_file import ASSERTION_RULES_PATH
from mediparse.infrastructure.data_access_rules import load_data_access_rules
from mediparse.infrastructure.extraction_config import (
    ENTITY_SELECTION_PATH,
    EXTRACTION_CATEGORIES_PATH,
)
from mediparse.infrastructure.mimic_tables import TABLES_PATH
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.repository_layout import CZECH_CORPUS
from mediparse.infrastructure.synthetic_marker import write_marker
from mediparse.synthetic.domain.corpus_audit import (
    NGRAM_SIZE,
    NORMALIZATION,
    AuditPin,
    AuditRecord,
)
from mediparse.synthetic.domain.corpus_provenance import (
    Generation,
    Translation,
    TranslationRun,
)
from mediparse.synthetic.infrastructure.plans_file import LABELS_PATH, PLANS_PATH
from mediparse.synthetic.infrastructure.sampler_config import SAMPLER_CONFIG_PATH
from mediparse.synthetic.infrastructure.synthetic_corpus import CORPUS_ROOT
from mediparse.synthetic.infrastructure.verbalization_template import (
    VERBALIZATION_TEMPLATE_PATH,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

    import pytest

    from mediparse.synthetic.domain.note_plan import NotePlan

REPOSITORY: Final = Path(__file__).parents[1]
REPOSITORY_EXTRACTION_CATEGORIES: Final = REPOSITORY / EXTRACTION_CATEGORIES_PATH
REPOSITORY_ENTITY_SELECTION: Final = REPOSITORY / ENTITY_SELECTION_PATH
REPOSITORY_ASSERTION_RULES: Final = REPOSITORY / ASSERTION_RULES_PATH
REPOSITORY_EXTRACTION_TERMS: Final = REPOSITORY / "config/extraction_terms.json"
REPOSITORY_ENTITY_AGREEMENT: Final = (
    REPOSITORY / "results/eda/17-entity-mentions/shoda-entit.json"
)
REPOSITORY_POOL_AGREEMENT: Final = (
    REPOSITORY / "results/eda/8-mentions/shoda-poolu.json"
)
TRANSLATION: Final = REPOSITORY / "translation"
AGE_MARKER_CASES: Final = json.loads(
    (REPOSITORY / "tests/fixtures/age_marker_cases.json").read_text(encoding="utf-8")
)
REPOSITORY_CONFIG: Final = REPOSITORY / SAMPLER_CONFIG_PATH
REPOSITORY_TEMPLATE: Final = REPOSITORY / VERBALIZATION_TEMPLATE_PATH
REPOSITORY_PLANS: Final = REPOSITORY / PLANS_PATH
REPOSITORY_LABELS: Final = REPOSITORY / LABELS_PATH
REPOSITORY_CORPUS: Final = REPOSITORY / CORPUS_ROOT
REPOSITORY_TABLES: Final = REPOSITORY / TABLES_PATH
REPOSITORY_TRAINING_SETTINGS: Final = REPOSITORY / "config" / "training_synthetic.json"
REPOSITORY_INPUT_CORPUS: Final = REPOSITORY / "config" / "input_corpus.json"
REPOSITORY_SPLIT_CONFIG: Final = REPOSITORY / "config" / "split.json"
REPOSITORY_COST_MODEL: Final = REPOSITORY / "config" / "cost_model.json"
REPOSITORY_MEASUREMENT_PROTOCOL: Final = (
    REPOSITORY / "config" / "measurement_protocol.json"
)
REPOSITORY_MIMIC_MANIFEST: Final = REPOSITORY / "results" / "mimic" / "manifest.json"
REPOSITORY_SECTION_HEADERS: Final = REPOSITORY / "config" / "section_headers.json"
REPOSITORY_DIAGNOSIS_CANDIDATES: Final = (
    REPOSITORY / "config" / "diagnosis_candidates.json"
)
REPOSITORY_MATRIX: Final = REPOSITORY / "config" / "matrix.json"
MATRIX_ROWS: Final = {
    "en-classical": "classical",
    "en-classical-strip": "classical",
    "en-classical-nonorm": "classical",
    "en-classical-novariants": "classical",
    "en-embeddings": "embeddings",
    "en-networks": "networks",
}
STRUCTURE_LABELS: Final = frozenset({"Name", "Unit No"})

COMMIT: Final = "c" * 40
NOTE_ID: Final = "90000001-DS-1"
SHORT_TEXT: Final = "a short synthetic note"
NOTE: Final = f"en/{NOTE_ID}.txt"
SHORT_NOTE: Final = {NOTE: SHORT_TEXT}
SENTENCE: Final = (
    "the old lighthouse keeper counted seven gulls before the storm "
    "reached the northern harbor wall"
)
CORPUS_SHA: Final = "a" * 64
PINNED: Final = {"discharge.csv.gz": "b" * 64, "radiology.csv.gz": "e" * 64}
DISCHARGE: Final = {"name": "discharge.csv.gz", "sha256": "b" * 64, "rows": 10}
RADIOLOGY: Final = {"name": "radiology.csv.gz", "sha256": "e" * 64, "rows": 20}
PIN: Final = AuditPin(PINNED, STRUCTURE_LABELS)
REVISION: Final = SourceRevision(commit=COMMIT, dirty=False)


def fixed_revision() -> SourceRevision:
    """Zdroj revize, který vždy vrátí ``REVISION``.

    Returns:
        Pevná revize bez dotazu na git.
    """
    return REVISION


def missing_revision() -> SourceRevision:
    """Zdroj revize, který selže jako git mimo repozitář.

    Raises:
        InvalidInputError: Vždy.
    """
    msg = "git chybí"
    raise InvalidInputError(msg)


def audit_record(**overrides: object) -> AuditRecord:
    """Záznam čistého auditu korpusu ``CORPUS_SHA`` proti referenci ``PINNED``.

    Returns:
        Záznam, v němž ``overrides`` nahradí jednotlivá pole JSON.
    """
    fields = {
        "corpus_sha256": CORPUS_SHA,
        "corpus_notes": 1,
        "ngram_size": NGRAM_SIZE,
        "normalization": NORMALIZATION,
        "structure_labels": sorted(STRUCTURE_LABELS),
        "synthetic_ngrams": 3,
        "reference": [DISCHARGE, RADIOLOGY],
        "shared_ngrams": 0,
        "colliding_subjects": 0,
        "tool_commit": COMMIT,
        "created_at": "2026-09-28T00:00:00+00:00",
    } | overrides
    return AuditRecord.model_validate_json(json.dumps(fields))


GENERATION_FIELDS: Final = {
    "seed": 0,
    "sampler_config_sha256": "1" * 64,
    "prompts_sha256": "3" * 64,
    "model": "claude-sonnet-5-5",
    "claude_code_version": "2.1.5",
    "generated_on": "2026-10-10",
    "specification_commit": COMMIT,
}
GENERATION_ARGS: Final = {
    "model": GENERATION_FIELDS["model"],
    "claude-code-version": GENERATION_FIELDS["claude_code_version"],
    "date": GENERATION_FIELDS["generated_on"],
    "specification-commit": GENERATION_FIELDS["specification_commit"],
}


def generation_record(**overrides: object) -> Generation:
    """Záznam generování korpusu ve tvaru ``GENERATION_FIELDS`` na disku.

    Returns:
        Záznam, v němž ``overrides`` (hodnoty ve tvaru JSON) nahradí jednotlivá pole.
    """
    return Generation.model_validate_json(json.dumps(GENERATION_FIELDS | overrides))


def plan_header(**overrides: object) -> PlanHeader:
    """Výchozí nastavení překladu s přepsatelnými poli.

    Returns:
        Validovaná hlavička plánu.
    """
    fields = {
        "model": "google/translategemma-12b-it",
        "revision": "d" * 40,
        "dtype": "bfloat16",
        "window": 2048,
        "max_model_len": 2048,
        "decoding": Decoding(temperature=0.0, stop_token_ids=(1, 106)),
        "masking": "[[n]]",
    } | overrides
    return PlanHeader.model_validate(fields)


def translation_record(**overrides: object) -> Translation:
    """Provenance překladu s jedním během a bez nesouladů značek.

    Returns:
        Záznam, v němž ``overrides`` nahradí jednotlivá pole.
    """
    run = TranslationRun(
        started=datetime(2026, 10, 7, 17, 21, tzinfo=UTC),
        requests_sha256="4" * 64,
        script_sha256="5" * 64,
        batch=25,
        filling="fixed",
        gpu="NVIDIA A40",
        cuda="13.0",
        packages={"vllm": "0.30.0"},
    )
    fields = {
        "setup": plan_header(),
        "requests_sha256": "4" * 64,
        "runs": (run,),
        "marker_mismatches": (),
    } | overrides
    return Translation.model_validate(fields)


@dataclass(frozen=True)
class PlansFake:
    """Zdroj plánů v paměti."""

    plans: tuple[NotePlan, ...]

    def load(self) -> tuple[NotePlan, ...]:
        """Plány v pořadí zadání.

        Returns:
            Uložené plány.
        """
        return self.plans


def load_script(path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte skript z adresáře translation jako modul a po testu po sobě uklidí.

    Args:
        path: Cesta ke skriptu.
        monkeypatch: Fixture, přes kterou se vrátí ``sys.path`` a ``sys.modules``.

    Returns:
        Načtený modul zaregistrovaný v ``sys.modules``.
    """
    monkeypatch.syspath_prepend(str(path.parent))
    for name in (path.stem, "note_parts", "markers", "records", "corpus", "collect"):
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, module)
    spec.loader.exec_module(module)
    return module


def export_payload(
    selection: tuple[str, ...] = tuple(Diagnosis), prevalence: float = 0.2
) -> dict[str, Any]:
    """Export parametrů pětice s nezávislými labely a jednotnou prevalencí.

    Returns:
        Strom JSON ve tvaru exportu sešitu 8.
    """
    return {
        "selection": list(selection),
        "prevalence": dict.fromkeys(selection, prevalence),
        "conditional": {
            row: {column: 1.0 if row == column else prevalence for column in selection}
            for row in selection
        },
        "mentions": {
            key: {
                "given_positive": 0.9,
                "given_negative": 0.05,
                "keywords": [f"{key} phrase", key.upper()],
            }
            for key in selection
        },
    }


BLOCKING_NAMES: tuple[str, ...] = tuple(
    variable.name for variable in load_data_access_rules().blocking
)


def blocking_reason(name: str) -> str:
    """Přečte důvod blokující proměnné ze sdíleného pravidla.

    Returns:
        Důvod proměnné s daným jménem.
    """
    return next(
        variable.reason
        for variable in load_data_access_rules().blocking
        if variable.name == name
    )


def mark_synthetic(directory: Path) -> Path:
    """Přidá do adresáře značku syntetiky.

    Returns:
        Týž adresář.
    """
    write_marker(directory, SyntheticMarker(prefix="t", rows=1))
    return directory


def repository_corpus(cohort: Path, split: Path) -> ModelCorpusPaths:
    """Sestaví cesty korpusu.

    Returns:
        Cesty s kandidáty a lexikonem z repozitáře.
    """
    return ModelCorpusPaths(
        lemmas=cohort.parent / "lemmas-en.parquet",
        cohort=cohort,
        split=split,
        candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
        lexicon=REPOSITORY_SECTION_HEADERS,
    )


@dataclass(frozen=True)
class FixedInput[T]:
    """Paměťový vstup s pevnou provenancí."""

    value: T
    sha256: str = "a" * 64
    source: str = "syntetický vstup"

    def read(self) -> Loaded[T]:
        """Vrátí hodnotu s provenancí.

        Returns:
            Pevný vstup.
        """
        return Loaded(self.value, self.sha256, self.source)


@dataclass(frozen=True)
class FixedArtifact:
    """Paměťový artefakt s pevným otiskem."""

    source: str = "syntetický výstup"
    digest: str = "b" * 64

    def sha256(self) -> str:
        """Vrátí pevný otisk.

        Returns:
            Otisk artefaktu.
        """
        return self.digest


def logged(
    caplog: pytest.LogCaptureFixture, logger: str, level: int | None = None
) -> list[str]:
    """Vybere celé zprávy daného loggeru, případně jen zadané úrovně.

    Returns:
        Zprávy v pořadí vydání.
    """
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == logger and (level is None or record.levelno == level)
    ]


def write_czech(root: Path, texts: Mapping[str, str]) -> None:
    """Zapíše české texty do schématu kohorty s prázdnými labely."""
    ParquetNoteTable(root / CZECH_CORPUS.name).write([
        InputNote(note_id, subject_of(note_id), Language.CS, text, frozenset())
        for note_id, text in texts.items()
    ])


def with_duplicate_first_key(text: str) -> tuple[str, str]:
    """Zdvojí první klíč JSON objektu se shodnou hodnotou.

    Returns:
        Upravený text a opakovaný klíč.
    """
    key, value = next(iter(json.loads(text).items()))
    duplicate = f"{json.dumps(key)}: {json.dumps(value)}, "
    return "{" + duplicate + text.lstrip()[1:], key
