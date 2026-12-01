"""Pořadí částí, poslední výstup a bezpečné odmítnutí chybných výstupů."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.translation_outputs import note_outputs
from tests.workdir_support import LAST_START, output, request, write_workdir

if TYPE_CHECKING:
    from pathlib import Path


def test_note_outputs_keep_plan_order_and_latest_key(tmp_path: Path) -> None:
    """Pozdější řádek vyhraje, pořadí zpráv a částí určuje plán."""
    requests = [
        request("b", "b1", "x"),
        request("a", "a", "x"),
        request("b", "b2", "x"),
    ]
    write_workdir(
        tmp_path,
        requests,
        [],
        [
            output("b2", "druhá", LAST_START),
            output("b1", "stará", LAST_START),
            output("a", "jiná", LAST_START),
            output("b1", "první", LAST_START),
        ],
    )
    found = note_outputs(tmp_path, [SimpleNamespace(**r) for r in requests])
    assert list(found) == ["b", "a"]
    assert [[o.text for o in parts] for parts in found.values()] == [
        ["první", "druhá"],
        ["jiná"],
    ]


@pytest.mark.parametrize(
    "content",
    [
        '{"key":"private-key","run":"2026-10-07T17:21:12+00:00","private":"private-text"}',
        "",
    ],
)
def test_note_outputs_refuse_missing_text_or_key_without_contents(
    tmp_path: Path, content: str
) -> None:
    """Chyba neobsahuje identifikátor ani obsah chybného řádku."""
    (tmp_path / "outputs.jsonl").write_text(content, encoding="utf-8")
    with pytest.raises(InvalidInputError) as error:
        note_outputs(
            tmp_path, [SimpleNamespace(note_id="private-note", key="private-key")]
        )
    assert "private" not in str(error.value)
