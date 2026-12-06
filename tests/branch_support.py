"""Malé větve evaluace sdílené ověřením skóre a uložení."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.split import Holdout
from mediparse.infrastructure.branch_model import SklearnBranchTrainer
from mediparse.infrastructure.sklearn_split import holdout_mask
from mediparse.infrastructure.stage_config import load_stage_config
from tests.model_support import SEPARABLE_VOCABULARY, diagnosis_notes, separable_notes
from tests.stage_support import network_stage_config, word2vec_stage_config
from tests.support import REPOSITORY

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mediparse.domain.clinical_text import TextNormalization
    from mediparse.domain.stage_tuning import StageTuningConfig
    from mediparse.domain.tuning import ParamValue
    from mediparse.infrastructure.branch_model import BranchModel


def branch_config(name: str) -> StageTuningConfig:
    """Vrátí malý config podle reprezentace testované větve.

    Returns:
        Config stupně obsahující pojmenovanou větev.
    """
    if name.startswith("w2v/"):
        config = word2vec_stage_config()
        families = load_stage_config(
            REPOSITORY / "config/stage_embeddings.json"
        ).families
        svm = next(f for f in families if f.family.value == "linear_svm")
        return config.model_copy(update={"families": (svm,)})
    if name.startswith("tok/"):
        return network_stage_config()
    return load_stage_config(REPOSITORY / "config/stage_classical.json")


def branch_training(
    name: str,
    scratch: Path,
    normalization: TextNormalization | None = None,
    vocabulary: tuple[str, str] = SEPARABLE_VOCABULARY,
    overrides: Mapping[str, ParamValue] | None = None,
) -> tuple[
    BranchModel, SklearnBranchTrainer, StageTuningConfig, dict[str, ParamValue], Holdout
]:
    """Natrénuje malou větev s pěticí labelů a oddělenou stop částí.

    Returns:
        Model, trenér, config, parametry a fold pro nezávislý scorer.
    """
    config = branch_config(name)
    branch = next(b for b in config.branches if b.name == name)
    params = {**branch.default_params(), **(overrides or {})}
    train = diagnosis_notes(separable_notes(18, vocabulary))
    test = train[:7]
    fold = Holdout(0, train, test)
    fit, validation = train, test
    if config.network is not None:
        mask = holdout_mask(train, config.network.stopping_parts, 7)
        fit = tuple(n for n, stop in zip(train, mask, strict=True) if not stop)
        validation = tuple(n for n, stop in zip(train, mask, strict=True) if stop)
    trainer = SklearnBranchTrainer(
        branch, params, normalization, 7, scratch, config.network
    )
    model = trainer.fit(
        [n.text for n in fit],
        {d: [n.has_label(d) for n in fit] for d in Diagnosis},
        [n.text for n in validation],
        {d: [n.has_label(d) for n in validation] for d in Diagnosis},
    )
    return model.model, trainer, config, params, fold
