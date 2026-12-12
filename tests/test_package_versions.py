"""Zjištění verzí knihoven pro run manifest."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mediparse.domain.stage_tuning import StageTuningConfig

import platform
from importlib.metadata import PackageNotFoundError
from unittest.mock import Mock, call

import pytest
import sklearn

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure import package_versions
from mediparse.infrastructure.package_versions import (
    TrainedModelEnvironment,
    installed_versions,
    model_packages,
)
from mediparse.infrastructure.stage_config import load_stage_config
from tests.manifest_support import training_manifest
from tests.stage_support import (
    network_stage_config,
    stage_config,
    transformer_stage_config,
    word2vec_stage_config,
)
from tests.support import REPOSITORY, fixed_revision


def test_reports_python_and_package_versions() -> None:
    """Python se čte z platform, ostatní z metadat distribuce."""
    versions = installed_versions(["python", "scikit-learn"])

    assert versions == {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
    }


def test_unknown_package_raises() -> None:
    """Neznámý balíček je programátorská chyba a projde výjimkou."""
    with pytest.raises(PackageNotFoundError):
        installed_versions(["no-such-package-xyz"])


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (stage_config(), ()),
        (word2vec_stage_config(), ("gensim",)),
        (network_stage_config(), ("torch", "transformers", "gensim")),
        (transformer_stage_config(), ("torch", "transformers", "tokenizers")),
    ],
)
def test_model_packages_only_include_model_dependencies(
    config: StageTuningConfig,
    expected: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Výběr knihoven nezavádí závislosti ladění a každé zařízení ověří jednou."""
    require = Mock()
    monkeypatch.setattr(package_versions, "require_device", require)
    assert model_packages(config) == expected
    assert require.call_count == len(config.encoders) + (config.network is not None)


@pytest.mark.parametrize(
    ("stage", "name", "expected", "devices"),
    [
        ("classical", "word/nb_svm", (), ()),
        ("embeddings", "word2vec/linear_svm", ("gensim",), ()),
        (
            "embeddings",
            "mmbert-base-mean/logreg",
            ("torch", "transformers", "tokenizers"),
            ("cuda",),
        ),
        ("networks", "word-tokens/fasttext", (), ()),
        (
            "networks",
            "word-tokens/multirescnn",
            ("torch", "transformers", "gensim"),
            ("cpu",),
        ),
    ],
)
def test_model_packages_for_branch(
    stage: str,
    name: str,
    expected: tuple[str, ...],
    devices: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provenance obsahuje jen balíčky větve a ověří přesně její zařízení."""
    config = load_stage_config(
        REPOSITORY / f"config/stage_{stage}.json"
    ).with_network_device("cpu")
    branch = config.branch({"branch": name})
    require = Mock()
    monkeypatch.setattr(package_versions, "require_device", require)
    assert model_packages(config, branch) == expected
    assert require.call_args_list == [call(device) for device in devices]


def test_trained_model_environment_captures_training_package_keys() -> None:
    """Inference zachytí skutečné verze stejných knihoven jako trénink."""
    training = training_manifest()
    environment = TrainedModelEnvironment(fixed_revision).prepare(training)
    assert environment.packages.keys() == training.environment.packages.keys()
    assert environment.source == fixed_revision()


def test_missing_training_package_is_invalid_input() -> None:
    """Chybějící balíček dodaného manifestu je chyba vstupu se jménem knihovny."""
    training = training_manifest()
    training = training.model_copy(
        update={
            "environment": training.environment.model_copy(
                update={"packages": {"mediparse-neexistuje": "1.0"}}
            )
        }
    )
    with pytest.raises(InvalidInputError, match="mediparse-neexistuje"):
        TrainedModelEnvironment(fixed_revision).prepare(training)
