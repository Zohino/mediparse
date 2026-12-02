"""Ruční plány ověřují cache, připisování a opravu přerušeného zápisu."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from tests.workdir_support import request, write_workdir

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

FILES = ("outputs.jsonl", "runs.jsonl", "batches.jsonl")
PREVIOUS = (
    '{"key": "B", "id": "n2", "run": "x", "text": "\\u010desky", '
    '"finish_reason": "stop", "output_tokens": 1}\n'
)


@pytest.fixture
def model(
    translate: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> SimpleNamespace:
    """Nahradí GPU a zaznamená konstrukce modelu, prompty a průběh zápisu.

    Returns:
        Pozorování falešného modelu.
    """
    state = SimpleNamespace(constructions=0, calls=[], counts=[])

    class LLM:
        def __init__(self, **_kwargs: object) -> None:
            state.constructions += 1

        @staticmethod
        def generate(prompts: list[dict], *_args: object, **_kwargs: object) -> list:
            ids = [prompt["prompt_token_ids"] for prompt in prompts]
            state.calls.append(ids)
            state.counts.append(
                tuple(
                    len(translate.read_records(tmp_path / name))
                    for name in ("outputs.jsonl", "batches.jsonl")
                )
            )
            return [
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            text=f"cs-{tokens[0]}", token_ids=[1], finish_reason="stop"
                        )
                    ]
                )
                for tokens in ids
            ]

    monkeypatch.setattr(translate, "_checked_gpu", lambda: {"gpu": "test"})
    monkeypatch.setattr(
        translate,
        "_run",
        lambda *_args: {"started": "2026-12-02T00:00:00.000000+00:00"},
    )
    monkeypatch.setattr(translate, "load_metrics", lambda *_args: {})
    monkeypatch.setattr(translate, "SamplingParams", SimpleNamespace)
    monkeypatch.setattr(translate, "LLM", LLM)
    monkeypatch.setattr(sys, "argv", ["translate.py", "--workdir", str(tmp_path)])
    return state


@pytest.fixture
def plan(tmp_path: Path) -> list[dict[str, object]]:
    """Zapíše dva různé klíče s ručně zvolenými tokeny.

    Returns:
        Požadavky A a B v pořadí plánu.
    """
    requests = [
        {**request("n1", "A", "syntetika"), "id": "n1", "prompt_token_ids": [1, 2]},
        {**request("n2", "B", "syntetika"), "id": "n2", "prompt_token_ids": [3]},
    ]
    write_workdir(tmp_path, requests, [], [])
    return requests


@pytest.mark.usefixtures("plan")
def test_second_run_does_not_load_model(
    translate: ModuleType, model: SimpleNamespace, tmp_path: Path
) -> None:
    """Druhý běh nenačte model, negeneruje a všechny soubory zachová."""
    assert translate.main() == 0
    assert model.constructions == 1
    assert model.calls == [[[1, 2], [3]]]
    previous = [(tmp_path / name).read_bytes() for name in FILES]
    assert translate.main() == 0
    assert model.constructions == 1
    assert model.calls == [[[1, 2], [3]]]
    assert [(tmp_path / name).read_bytes() for name in FILES] == previous


def test_identical_parts_are_translated_once(
    translate: ModuleType,
    model: SimpleNamespace,
    plan: list,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Třetí část sdílí A s první, takže model vidí jen A a B."""
    write_workdir(tmp_path, [*plan, {**plan[0], "id": "n3_1", "note_id": "n3"}], [], [])
    assert translate.main() == 0
    assert model.calls == [[[1, 2], [3]]]
    assert "Požadavků 3, různých klíčů v plánu 2, k překladu 2." in caplog.messages
    outputs = translate.read_records(tmp_path / "outputs.jsonl")
    assert [row["key"] for row in outputs] == ["A", "B"]
    assert [row["id"] for row in outputs] == ["n1", "n2"]
    batches = translate.read_records(tmp_path / "batches.jsonl")
    assert len(batches) == 1
    assert batches[0]["requests"] == 2


@pytest.mark.usefixtures("plan")
def test_previous_records_are_kept_byte_for_byte(
    translate: ModuleType, model: SimpleNamespace, tmp_path: Path
) -> None:
    """Připsání zachová escape i původní mezery ve všech třech souborech."""
    previous = (PREVIOUS, '{"started":"x"}\n', '{"run":"x"}\n')
    for name, text in zip(FILES, previous, strict=True):
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert translate.main() == 0
    assert model.calls == [[[1, 2]]]
    for name, text in zip(FILES, previous, strict=True):
        assert (tmp_path / name).read_bytes().startswith(text.encode())
        assert len(translate.read_records(tmp_path / name)) == 2
    assert translate.read_records(tmp_path / "outputs.jsonl")[1]["key"] == "A"


@pytest.mark.usefixtures("plan")
def test_torn_tail_is_dropped_and_retranslated(
    translate: ModuleType,
    model: SimpleNamespace,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Šestnáct bajtů neúplného A se odstraní a A se přeloží znovu."""
    path = tmp_path / "outputs.jsonl"
    path.write_text(PREVIOUS + '{"key": "A", "te', encoding="utf-8")
    assert translate.main() == 0
    assert model.calls == [[[1, 2]]]
    assert path.read_bytes().startswith(PREVIOUS.encode())
    assert [row["key"] for row in translate.read_records(path)] == ["B", "A"]
    assert any(
        record.levelname == "WARNING"
        and record.message
        == (
            "outputs.jsonl končí neúplným záznamem po přerušeném zápisu, "
            "odříznuto 16 bajtů."
        )
        for record in caplog.records
    )


@pytest.mark.usefixtures("plan")
def test_each_batch_is_appended(
    translate: ModuleType,
    model: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Před druhým generováním jsou výstup i měření první dávky na disku."""
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--batch", "1"])
    assert translate.main() == 0
    assert model.counts == [(0, 0), (1, 1)]
    assert [
        row["key"] for row in translate.read_records(tmp_path / "outputs.jsonl")
    ] == ["A", "B"]
    assert len(translate.read_records(tmp_path / "batches.jsonl")) == 2


def test_ids_select_part_sharing_key_with_earlier_request(
    translate: ModuleType,
    model: SimpleNamespace,
    plan: list,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Filtr ID vybere pozdější část i se shodným klíčem."""
    write_workdir(
        tmp_path, [plan[0], {**plan[0], "id": "n3_1", "note_id": "n3"}], [], []
    )
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--ids", "n3_1"])
    assert translate.main() == 0
    assert model.calls == [[[1, 2]]]
    outputs = translate.read_records(tmp_path / "outputs.jsonl")
    assert len(outputs) == 1
    assert (outputs[0]["key"], outputs[0]["id"]) == ("A", "n3_1")


@pytest.mark.parametrize(
    ("content", "expected"),
    [(None, None), (b"", b""), (b'{"a": 1}\n', b'{"a": 1}\n'), (b'{"a"', b"")],
)
def test_drop_torn_tail_keeps_complete_records(
    translate: ModuleType,
    tmp_path: Path,
    content: bytes | None,
    expected: bytes | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Chybějící, prázdný a úplný soubor zůstanou, samotný půlřádek zmizí."""
    path = tmp_path / "records.jsonl"
    if content is not None:
        path.write_bytes(content)
    translate.drop_torn_tail(path)
    assert (path.read_bytes() if path.exists() else None) == expected
    if content == expected:
        assert caplog.records == []


@pytest.mark.usefixtures("plan", "model")
def test_torn_run_and_batch_tails_are_dropped(
    translate: ModuleType, tmp_path: Path
) -> None:
    """Oprava odstraní půlřádky běhu i dávky a zachová jejich úplné záznamy."""
    previous = {"runs.jsonl": '{"started":"x"}\n', "batches.jsonl": '{"run":"x"}\n'}
    for name, tail in (("runs.jsonl", '{"sta'), ("batches.jsonl", '{"ru')):
        (tmp_path / name).write_text(previous[name] + tail, encoding="utf-8")
    assert translate.main() == 0
    for name, prefix in previous.items():
        assert (tmp_path / name).read_bytes().startswith(prefix.encode())
        assert len(translate.read_records(tmp_path / name)) == 2
