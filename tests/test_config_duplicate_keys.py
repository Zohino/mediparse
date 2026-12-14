"""Všechny configy psané člověkem odmítají opakovaný klíč JSON."""

from __future__ import annotations

import re
from functools import partial
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure import data_access_rules
from mediparse.infrastructure.decision_rule_file import load_decision_rule
from mediparse.infrastructure.diagnosis_candidates_file import (
    load_diagnosis_codes,
    load_diagnosis_variants,
    load_text_normalization,
)
from mediparse.infrastructure.extraction_config import (
    load_entity_selection,
    load_extraction_categories,
)
from mediparse.infrastructure.input_corpus_rule import load_input_corpus_rule
from mediparse.infrastructure.matrix_manifest import load_matrix
from mediparse.infrastructure.mimic_tables import load_mimic_tables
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
from tests.support import REPOSITORY, with_duplicate_first_key

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

CONFIG_LOADERS: tuple[tuple[str, Callable[[Path], object]], ...] = (
    ("decision_rule.json", load_decision_rule),
    ("diagnosis_candidates.json", load_diagnosis_codes),
    ("diagnosis_candidates.json", partial(load_text_normalization, variants=False)),
    ("diagnosis_candidates.json", partial(load_text_normalization, variants=True)),
    ("diagnosis_candidates.json", load_diagnosis_variants),
    (
        "extraction_categories.json",
        partial(
            load_extraction_categories,
            lexicon=REPOSITORY_LEXICON,
        ),
    ),
    ("extraction_entities.json", load_entity_selection),
    ("input_corpus.json", load_input_corpus_rule),
    ("matrix.json", load_matrix),
    ("mimic_tables.json", load_mimic_tables),
    ("refinement.json", load_refinement_config),
    ("stage_classical.json", load_stage_config),
    ("stage_embeddings.json", load_stage_config),
    ("stage_networks.json", load_stage_config),
    ("stage_transformers.json", load_stage_config),
    ("transformer_pilot.json", load_pilot_config),
    ("section_headers.json", load_section_lexicon),
    ("split.json", load_split_config),
    ("synthetic_plan.json", load_sampler_config),
    ("training.json", load_training_settings),
    ("training_synthetic.json", load_training_settings),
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
        "extraction_terms.json",
        "text_mentions.json",
    } == {filename for filename, _ in CONFIG_LOADERS}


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
