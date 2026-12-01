"""Provenance skládá generaci z hodnoty a otisku načteného configu."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

from mediparse.domain.digest import Loaded
from mediparse.synthetic.application.corpus_provenance import (
    CorpusProvenance,
    ProvenanceWritten,
)
from mediparse.synthetic.infrastructure.audit_pin import load_audit_pin
from mediparse.synthetic.infrastructure.synthetic_corpus import CorpusDirectory
from tests.support import REPOSITORY_CONFIG, SHORT_NOTE, generation_record

if TYPE_CHECKING:
    from mediparse.synthetic.domain.note_plan import NotePlan
    from mediparse.synthetic.domain.synthetic_plan import SamplerConfig
    from tests.conftest import AuditFiles


def test_generation_takes_seed_and_digest_from_loaded_config(
    audit_files: AuditFiles,
    sampler_config: SamplerConfig,
    verbalization_template: str,
    repository_plans: tuple[NotePlan, ...],
) -> None:
    """Generace nese otisk z portu a metadata z argumentů."""
    metadata = generation_record()
    corpus = CorpusDirectory(audit_files.audited_corpus(SHORT_NOTE))
    config, plans = Mock(), Mock()
    config.read.return_value = Loaded(sampler_config, "a" * 64, "config")
    plans.load.return_value = repository_plans

    outcome = CorpusProvenance(corpus, plans, config, verbalization_template).run(
        load_audit_pin(audit_files.tables, REPOSITORY_CONFIG),
        model=metadata.model,
        claude_code_version=metadata.claude_code_version,
        generated_on=metadata.generated_on,
        specification_commit=metadata.specification_commit,
    )

    assert isinstance(outcome, ProvenanceWritten)
    record = corpus.provenance_record()
    assert record is not None
    assert record.generation.sampler_config_sha256 == "a" * 64
    assert record.generation.seed == sampler_config.seed
    assert record.generation.model == metadata.model
    assert record.generation.claude_code_version == metadata.claude_code_version
    assert record.generation.generated_on == metadata.generated_on
    assert record.generation.specification_commit == metadata.specification_commit
