"""Ruční a plánové orákulum asertace zmínek."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from tests.support import REPOSITORY_ASSERTION_RULES

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "violation", ["two-statuses", "two-roles", "uppercase", "affirmed"]
)
def test_invalid_rules(tmp_path: Path, violation: str) -> None:
    """Loader odmítne nejednoznačné a nenormalizované fráze i tvrzený signál."""
    rules = json.loads(REPOSITORY_ASSERTION_RULES.read_text(encoding="utf-8"))
    match violation:
        case "two-statuses":
            rules["cues"]["uncertain"]["before"].append("no")
        case "two-roles":
            rules["pseudo"].append("but")
        case "uppercase":
            rules["cues"]["negated"]["before"].append("NO")
        case "affirmed":
            rules["cues"]["affirmed"] = {"before": [], "after": []}
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(rules), encoding="utf-8")
    with pytest.raises(InvalidInputError):
        load_assertion_rules(path)
