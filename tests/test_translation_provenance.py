"""Use case provenance překladu nad fakes: vazba na korpus, audit a zápis."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.language import Language
from mediparse.synthetic.application.corpus_provenance import (
    ProvenanceRefused,
    ProvenanceWritten,
)
from mediparse.synthetic.application.translation_provenance import TranslationProvenance
from mediparse.synthetic.domain.corpus_provenance import (
    InvalidProvenanceRecordError,
    ProvenanceRecord,
    Translation,
)
from mediparse.synthetic.domain.translation_consistency import TranslatedNote
from mediparse.synthetic.infrastructure.translation_workdir import TranslationWorkdir
from tests.support import (
    CORPUS_SHA,
    PIN,
    audit_record,
    generation_record,
    translation_record,
)
from tests.workdir_support import (
    read_plan_lines,
    sha256_text,
    write_plan_lines,
    write_single_part_workdir,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mediparse.synthetic.domain.corpus_audit import AuditRecord

NEW_AUDIT_FILE = "8" * 64
OLD_AUDIT_FILE = "9" * 64


@dataclass
class _Corpus:
    texts: dict[Language, dict[str, str]]
    sha256: str = CORPUS_SHA
    record: AuditRecord = field(default_factory=audit_record)
    provenance: ProvenanceRecord | None = field(
        default_factory=lambda: ProvenanceRecord(
            generation=generation_record(), audit_sha256=OLD_AUDIT_FILE
        )
    )
    audit_file: str = NEW_AUDIT_FILE
    saved: list[ProvenanceRecord] = field(default_factory=list)

    def notes(self, language: Language) -> dict[str, str]:
        return self.texts.get(language, {})

    def fingerprint(self) -> str | None:
        return self.sha256

    def audit_record(self) -> AuditRecord:
        return self.record

    def audit_sha256(self) -> str:
        return self.audit_file

    def provenance_record(self) -> ProvenanceRecord | None:
        return self.provenance

    def save_provenance(self, record: ProvenanceRecord) -> None:
        self.saved.append(record)


@dataclass(frozen=True)
class _Source:
    notes_: tuple[TranslatedNote, ...]
    record: Translation = field(default_factory=translation_record)

    def translation(self) -> Translation:
        return self.record

    def notes(self) -> tuple[TranslatedNote, ...]:
        return self.notes_


def _texts() -> dict[Language, dict[str, str]]:
    return {
        Language.EN: {"n1": "one ___", "n2": "two ___ ___"},
        Language.CS: {"n1": "jedna ___\n", "n2": "dva ___\n\nx\n"},
    }


def _replace(
    texts: dict[Language, dict[str, str]], language: Language, **changes: str | None
) -> dict[Language, dict[str, str]]:
    changed = {**texts[language], **changes}
    return texts | {
        language: {
            note_id: text for note_id, text in changed.items() if text is not None
        }
    }


def _source() -> _Source:
    return _Source((
        TranslatedNote("n1", sha256_text("one ___"), ("jedna ___",)),
        TranslatedNote("n2", sha256_text("two ___ ___"), ("dva ___", "x")),
    ))


def _run(corpus: _Corpus, source: _Source) -> ProvenanceRefused | ProvenanceWritten:
    return TranslationProvenance(corpus, source).run(PIN)


def test_success_keeps_generation_and_writes_translation() -> None:
    """Zápis ponechá generování, doplní translation s nesoulady a nový audit_sha256."""
    corpus = _Corpus(_texts())

    assert _run(corpus, _source()) == ProvenanceWritten()

    (saved,) = corpus.saved
    assert saved.generation == generation_record()
    assert saved.audit_sha256 == NEW_AUDIT_FILE
    assert saved.translation is not None
    assert saved.translation.marker_mismatches == ("n2",)
    assert saved.translation.setup == translation_record().setup


def test_missing_provenance_is_refused() -> None:
    """Bez provenance generování není co doplňovat."""
    corpus = _Corpus(_texts(), provenance=None)

    assert _run(corpus, _source()) == ProvenanceRefused(
        "Korpus nemá provenance generování, nejdřív ji zapiš."
    )
    assert corpus.saved == []


def test_flat_record_is_refused_with_schema_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neplatný záznam provenance vrátí důvod chyby schématu a nic nezapíše."""
    corpus = _Corpus(_texts())

    def invalid_record() -> ProvenanceRecord:
        raise InvalidProvenanceRecordError

    monkeypatch.setattr(corpus, "provenance_record", invalid_record)

    assert _run(corpus, _source()) == ProvenanceRefused(
        "Záznam provenance neodpovídá schématu."
    )
    assert corpus.saved == []


def test_corpus_not_matching_audit_is_refused() -> None:
    """Korpus změněný po auditu provenance nedostane."""
    corpus = _Corpus(_texts(), sha256="d" * 64)

    assert _run(corpus, _source()) == ProvenanceRefused(
        "Korpus se od auditovaného liší, po změně je nutný nový audit."
    )
    assert corpus.saved == []


def test_corpus_without_czech_is_refused() -> None:
    """Bez cs.parquet není co k čemu vázat."""
    corpus = _Corpus({Language.EN: {"n1": "one ___"}})

    assert _run(corpus, _source()) == ProvenanceRefused("Korpus nemá český překlad.")
    assert corpus.saved == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            lambda texts: _replace(texts, Language.EN, n1="changed ___"),
            "originál se od požadavku změnil",
        ),
        (
            lambda texts: _replace(texts, Language.CS, n3="tři\n"),
            "překlad nemá anglický originál",
        ),
        (
            lambda texts: _replace(texts, Language.CS, n2=None),
            "chybí překlad anglické zprávy",
        ),
        (
            lambda texts: _replace(texts, Language.CS, n1="upraveno ___\n"),
            "poměr délky 1.86 leží mimo 0.8 až 1.6",
        ),
        (
            lambda texts: _replace(texts, Language.CS, n1="jiná ___\n"),
            "text není složením výstupů překladu",
        ),
    ],
    ids=[
        "changed-original",
        "extra-note",
        "missing-note",
        "edited-czech",
        "edited-czech-binding",
    ],
)
def test_corpus_not_bound_to_workdir_is_refused(
    change: Callable[[dict[Language, dict[str, str]]], dict[Language, dict[str, str]]],
    reason: str,
) -> None:
    """Změněný originál, jiná množina note_id i ručně upravený překlad zápis zablokují."""
    corpus = _Corpus(change(_texts()))

    outcome = _run(corpus, _source())

    assert isinstance(outcome, ProvenanceRefused)
    assert reason in outcome.reason
    assert corpus.saved == []


def test_incomplete_translation_is_refused_before_binding() -> None:
    """Prázdný překlad zablokuje zápis, i když sedí s výstupy pracovního adresáře."""
    texts = {Language.EN: {"n1": "one ___"}, Language.CS: {"n1": ""}}
    source = _Source((TranslatedNote("n1", sha256_text("one ___"), ("",)),))
    corpus = _Corpus(texts)

    outcome = _run(corpus, source)

    assert isinstance(outcome, ProvenanceRefused)
    assert "prázdný" in outcome.reason
    assert corpus.saved == []


def test_masked_translation_binds_to_restored_czech() -> None:
    """Masking z provenance překladu řídí obnovu značek při vazbě na cs.parquet."""
    source = _Source(
        (
            TranslatedNote("n1", sha256_text("one ___"), ("jedna [[1]]",)),
            TranslatedNote("n2", sha256_text("two ___ ___"), ("dva [[1]]", "x [[2]]")),
        ),
        translation_record(),
    )
    texts = _replace(_texts(), Language.CS, n2="dva ___\n\nx ___\n")
    corpus = _Corpus(texts)

    assert _run(corpus, source) == ProvenanceWritten()

    (saved,) = corpus.saved
    assert saved.translation is not None
    assert saved.translation.setup.masking == "[[n]]"


def test_provenance_records_plan_and_run_settings(tmp_path: Path) -> None:
    """Zápis provenance zachová nastavení plánu a skutečně použitého běhu."""
    write_single_part_workdir(tmp_path, {"n1": ("one ___", "jedna ___")})
    lines = read_plan_lines(tmp_path)
    lines[0]["max_model_len"] = 8192
    write_plan_lines(tmp_path, lines)
    run_path = tmp_path / "runs.jsonl"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run.update(batch=256, filling="continuous")
    run_path.write_text(json.dumps(run) + "\n", encoding="utf-8")
    corpus = _Corpus({
        Language.EN: {"n1": "one ___"},
        Language.CS: {"n1": "jedna ___\n"},
    })
    source = TranslationWorkdir(tmp_path)

    assert TranslationProvenance(corpus, source).run(PIN) == ProvenanceWritten()
    record = ProvenanceRecord.model_validate_json(corpus.saved[0].model_dump_json())

    assert record.translation is not None
    assert record.translation.setup.max_model_len == 8192
    assert record.translation.runs[0].batch == 256
    assert record.translation.runs[0].filling == "continuous"
