"""Zjištění verzí knihoven pro run manifest."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mediparse.domain.stage_tuning import StageTuningConfig

import platform
from importlib.metadata import PackageNotFoundError
from unittest.mock import Mock

import pytest
import sklearn

from mediparse.infrastructure import package_versions
from mediparse.infrastructure.package_versions import installed_versions, model_packages
from tests.stage_support import (
    network_stage_config,
    stage_config,
    transformer_stage_config,
    word2vec_stage_config,
)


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
