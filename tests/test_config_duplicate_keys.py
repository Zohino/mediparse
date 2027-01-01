"""Všechny configy psané člověkem odmítají opakovaný klíč JSON."""

from __future__ import annotations

import re
from functools import partial
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure import data_access_rules
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from mediparse.infrastructure.bootstrap_plan_file import load_bootstrap_plan
from mediparse.infrastructure.calibration_plan_file import load_calibration_plan
from mediparse.infrastructure.cost_model_file import load_cost_model
from mediparse.infrastructure.diagnosis_candidates_file import (
    load_candidate_prefixes,
    load_diagnosis_codes,
    load_diagnosis_variants,
    load_text_normalization,
)
from mediparse.infrastructure.ext_notes import load_ext_notes_config
from mediparse.infrastructure.extraction_config import (
    load_entity_selection,
    load_extraction_categories,
)
from mediparse.infrastructure.extraction_terms_file import load_extraction_terms
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from mediparse.infrastructure.input_corpus_rule import load_input_corpus_rule
from mediparse.infrastructure.matrix_manifest import load_matrix
from mediparse.infrastructure.measurement_protocol_file import load_measurement_protocol
from mediparse.infrastructure.mimic_tables import load_mimic_tables
from mediparse.infrastructure.ner_config import load_ner_config
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.infrastructure.split_config import load_split_config
from mediparse.infrastructure.stage_config import (
    load_pilot_config,
    load_refinement_config,
    load_stage_config,
)
from mediparse.infrastructure.training_config import load_training_settings
from mediparse.synthetic.infrastructure.sampler_config import load_sampler_config
from tests.section_support import REPOSITORY_LEXICON
from tests.support import (
    REPOSITORY,
    REPOSITORY_EXTRACTION_TERMS,
    with_duplicate_first_key,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

CONFIG_LOADERS = (
    pytest.param("calibration.json", load_calibration_plan, id="calibration"),
    pytest.param("ner_models.json", load_ner_config, id="ner-models"),
    pytest.param("quality_intervals.json", load_bootstrap_plan, id="quality-intervals"),
    pytest.param("ext_notes.json", load_ext_notes_config, id="ext-notes"),
    pytest.param("assertion_rules.json", load_assertion_rules, id="assertion-rules"),
    pytest.param(
        "diagnosis_candidates.json",
        partial(load_gazetteer, REPOSITORY_EXTRACTION_TERMS),
        id="gazetteer",
    ),
    pytest.param("cost_model.json", load_cost_model, id="cost-model"),
    pytest.param("extraction_terms.json", load_extraction_terms, id="extraction-terms"),
    pytest.param(
        "diagnosis_candidates.json", load_candidate_prefixes, id="candidate-prefixes"
    ),
    pytest.param(
        "measurement_protocol.json",
        load_measurement_protocol,
        id="measurement_protocol.json-load_measurement_protocol",
    ),
    pytest.param(
        "diagnosis_candidates.json",
        load_diagnosis_codes,
        id="diagnosis_candidates.json-load_diagnosis_codes",
    ),
    pytest.param(
        "diagnosis_candidates.json",
        partial(load_text_normalization, variants=False),
        id="diagnosis_candidates.json-load_text_normalization-no-variants",
    ),
    pytest.param(
        "diagnosis_candidates.json",
        partial(load_text_normalization, variants=True),
        id="diagnosis_candidates.json-load_text_normalization-variants",
    ),
    pytest.param(
        "diagnosis_candidates.json",
        load_diagnosis_variants,
        id="diagnosis_candidates.json-load_diagnosis_variants",
    ),
    pytest.param(
        "extraction_categories.json",
        partial(load_extraction_categories, lexicon=REPOSITORY_LEXICON),
        id="extraction_categories.json-load_extraction_categories",
    ),
    pytest.param(
        "extraction_entities.json",
        load_entity_selection,
        id="extraction_entities.json-load_entity_selection",
    ),
    pytest.param(
        "input_corpus.json",
        load_input_corpus_rule,
        id="input_corpus.json-load_input_corpus_rule",
    ),
    pytest.param("matrix.json", load_matrix, id="matrix.json-load_matrix"),
    pytest.param(
        "mimic_tables.json", load_mimic_tables, id="mimic_tables.json-load_mimic_tables"
    ),
    pytest.param(
        "refinement.json",
        load_refinement_config,
        id="refinement.json-load_refinement_config",
    ),
    pytest.param(
        "stage_classical.json",
        load_stage_config,
        id="stage_classical.json-load_stage_config",
    ),
    pytest.param(
        "stage_embeddings.json",
        load_stage_config,
        id="stage_embeddings.json-load_stage_config",
    ),
    pytest.param(
        "stage_networks.json",
        load_stage_config,
        id="stage_networks.json-load_stage_config",
    ),
    pytest.param(
        "stage_transformers.json",
        load_stage_config,
        id="stage_transformers.json-load_stage_config",
    ),
    pytest.param(
        "transformer_pilot.json",
        load_pilot_config,
        id="transformer_pilot.json-load_pilot_config",
    ),
    pytest.param(
        "section_headers.json",
        load_section_lexicon,
        id="section_headers.json-load_section_lexicon",
    ),
    pytest.param("split.json", load_split_config, id="split.json-load_split_config"),
    pytest.param(
        "synthetic_plan.json",
        load_sampler_config,
        id="synthetic_plan.json-load_sampler_config",
    ),
    pytest.param(
        "training.json",
        load_training_settings,
        id="training.json-load_training_settings",
    ),
    pytest.param(
        "training_synthetic.json",
        load_training_settings,
        id="training_synthetic.json-load_training_settings",
    ),
)


@pytest.mark.parametrize(("filename", "loader"), CONFIG_LOADERS)
def test_config_with_duplicate_key_is_rejected(
    tmp_path: Path, filename: str, loader: Callable[[Path], object]
) -> None:
    """Shodná hodnota opakovaného klíče projde schématem, ale loader ji odmítne."""
    text, key = with_duplicate_first_key(
        (REPOSITORY / "config" / filename).read_text(encoding="utf-8")
    )
    path = tmp_path / filename
    path.write_text(text, encoding="utf-8")

    with pytest.raises(InvalidInputError, match=rf"duplicitní klíč: {re.escape(key)}"):
        loader(path)


def test_every_python_config_is_covered() -> None:
    """Nový config vyžaduje doplnění ověření loaderu."""
    assert {path.name for path in (REPOSITORY / "config").glob("*.json")} - {
        "text_mentions.json",
    } == {parameter.values[0] for parameter in CONFIG_LOADERS}


def test_data_access_with_duplicate_key_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pravidla z dat balíčku také odmítnou opakovaný klíč."""
    text, _ = with_duplicate_first_key(
        (REPOSITORY / "src/mediparse/domain/data_access.json").read_text(
            encoding="utf-8"
        )
    )
    (tmp_path / "data_access.json").write_text(text, encoding="utf-8")
    monkeypatch.setattr(data_access_rules, "files", lambda _package: tmp_path)

    with pytest.raises(InvalidInputError, match="duplicitní klíč"):
        data_access_rules.load_data_access_rules()
