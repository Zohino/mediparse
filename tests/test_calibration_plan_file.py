"""Meze a cizí klíče vědeckého plánu kalibrace."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.calibration_plan_file import load_calibration_plan

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "content",
    ['{"parts": 1, "seed": 0}', '{"parts": 5, "seed": 0, "part": 3}'],
)
def test_invalid_calibration_plan_is_refused(tmp_path: Path, content: str) -> None:
    """Plán odmítne jedinou část i překlep v názvu klíče."""
    path = tmp_path / "calibration.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(InvalidInputError):
        load_calibration_plan(path)
