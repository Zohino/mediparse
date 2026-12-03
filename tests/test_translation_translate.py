"""Ruční plány ověřují cache, připisování a opravu přerušeného zápisu."""

from __future__ import annotations

import fcntl
import json
import sys
import tracemalloc
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from tests.workdir_support import key, request, write_large_plan, write_workdir

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from types import ModuleType

FILES = ("outputs.jsonl", "runs.jsonl", "batches.jsonl")
PREVIOUS = (
    '{"key": "B", "id": "n2", "run": "x", "text": "\\u010desky", '
    '"finish_reason": "stop", "output_tokens": 1}\n'
)


def _engine_output(
    request_id: str, ids: list[int], *, finished: bool
) -> SimpleNamespace:
    """Sestaví hotový nebo průběžný výstup falešného enginu.

    Returns:
        Výstup požadavku s textem jen při dokončení.
    """
    return SimpleNamespace(
        request_id=request_id,
        finished=finished,
        outputs=[
            SimpleNamespace(text=f"cs-{ids[0]}", token_ids=[1], finish_reason="stop")
        ]
        if finished
        else [],
    )


@pytest.fixture
def model(
    records: ModuleType,
    translate: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> SimpleNamespace:
    """Nahradí GPU a zaznamená konstrukce modelu, prompty a průběh zápisu.

    Returns:
        Pozorování falešného modelu.
    """
    state = SimpleNamespace(
        constructions=0, calls=[], counts=[], clock=0.0, step_count=0, steps={}
    )

    class Engine:
        def __init__(self) -> None:
            self.running = {}
            self.added = []

        def add_request(
            self, request_id: str, prompt: dict, _params: SimpleNamespace
        ) -> None:
            ids = prompt["prompt_token_ids"]
            self.running[request_id] = (ids, state.steps.get(ids[0], 1))
            self.added.append(ids)

        def step(self) -> list:
            if self.added:
                state.calls.append(self.added)
                self.added = []
                state.counts.append(
                    tuple(
                        len(list(records.read_records(tmp_path / name)))
                        for name in ("outputs.jsonl", "batches.jsonl")
                    )
                )
            state.clock += 1.0
            state.step_count += 1
            outputs = [
                _engine_output(request_id, ids, finished=left == 1)
                for request_id, (ids, left) in self.running.items()
            ]
            self.running = {
                request_id: (ids, left - 1)
                for request_id, (ids, left) in self.running.items()
                if left > 1
            }
            return outputs

    state.engine = Engine()

    class LLM:
        def __init__(self, **_kwargs: object) -> None:
            state.constructions += 1
            self.llm_engine = state.engine

    monkeypatch.setattr(
        translate, "time", SimpleNamespace(perf_counter=lambda: state.clock)
    )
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


def test_identical_parts_are_translated_once(  # ruff: ignore[too-many-arguments]
    *,
    records: ModuleType,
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
    assert (
        "Shard 0 z 1: požadavků 3, různých klíčů v plánu 2, k překladu 2."
        in caplog.messages
    )
    outputs = list(records.read_records(tmp_path / "outputs.jsonl"))
    assert [row["key"] for row in outputs] == ["A", "B"]
    assert [row["id"] for row in outputs] == ["n1", "n2"]
    batches = list(records.read_records(tmp_path / "batches.jsonl"))
    assert len(batches) == 1
    assert batches[0]["requests"] == 2


@pytest.mark.usefixtures("plan")
def test_previous_records_are_kept_byte_for_byte(
    records: ModuleType, translate: ModuleType, model: SimpleNamespace, tmp_path: Path
) -> None:
    """Připsání zachová escape i původní mezery ve všech třech souborech."""
    previous = (PREVIOUS, '{"started":"x"}\n', '{"run":"x"}\n')
    for name, text in zip(FILES, previous, strict=True):
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert translate.main() == 0
    assert model.calls == [[[1, 2]]]
    for name, text in zip(FILES, previous, strict=True):
        assert (tmp_path / name).read_bytes().startswith(text.encode())
        assert len(list(records.read_records(tmp_path / name))) == 2
    assert list(records.read_records(tmp_path / "outputs.jsonl"))[1]["key"] == "A"


@pytest.mark.usefixtures("plan")
def test_torn_tail_is_dropped_and_retranslated(
    records: ModuleType,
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
    assert [row["key"] for row in records.read_records(path)] == ["B", "A"]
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
    records: ModuleType,
    translate: ModuleType,
    model: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Před druhým generováním jsou výstup i měření první dávky na disku."""
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--batch", "1"])
    assert translate.main() == 0
    assert model.counts == [(0, 0), (1, 1)]
    assert [row["key"] for row in records.read_records(tmp_path / "outputs.jsonl")] == [
        "A",
        "B",
    ]
    assert len(list(records.read_records(tmp_path / "batches.jsonl"))) == 2


def test_ids_select_part_sharing_key_with_earlier_request(  # ruff: ignore[too-many-arguments]
    *,
    records: ModuleType,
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
    outputs = list(records.read_records(tmp_path / "outputs.jsonl"))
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
    records: ModuleType, translate: ModuleType, tmp_path: Path
) -> None:
    """Oprava odstraní půlřádky běhu i dávky a zachová jejich úplné záznamy."""
    previous = {"runs.jsonl": '{"started":"x"}\n', "batches.jsonl": '{"run":"x"}\n'}
    for name, tail in (("runs.jsonl", '{"sta'), ("batches.jsonl", '{"ru')):
        (tmp_path / name).write_text(previous[name] + tail, encoding="utf-8")
    assert translate.main() == 0
    for name, prefix in previous.items():
        assert (tmp_path / name).read_bytes().startswith(prefix.encode())
        assert len(list(records.read_records(tmp_path / name))) == 2


@pytest.fixture
def shard_plan(tmp_path: Path) -> None:
    """Zapíše plán P: zbytky klíčů 0, 4, 5 a 7 modulo 3 jsou 0, 1, 2 a 1."""
    write_workdir(
        tmp_path,
        [
            {
                **request(note, key(number), "syntetika"),
                "id": f"r{index}",
                "prompt_token_ids": [token],
            }
            for index, (note, number, token) in enumerate(
                [
                    ("n1", 0, 10),
                    ("n1", 4, 11),
                    ("n2", 5, 12),
                    ("n2", 4, 11),
                    ("n3", 7, 13),
                ],
                1,
            )
        ],
        [],
        [],
    )


@pytest.mark.usefixtures("shard_plan")
def test_shard_translates_only_its_keys(  # ruff: ignore[too-many-arguments]
    *,
    records: ModuleType,
    translate: ModuleType,
    model: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Shard 1 dostane jen 4 a 7, sdílená čtyřka se přeloží jednou."""
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--shard", "1", "--shards", "3"])
    assert translate.main() == 0
    assert model.calls == [[[11], [13]]]
    rows = list(records.read_records(tmp_path / "outputs.1-of-3.jsonl"))
    assert [row["key"] for row in rows] == [key(4), key(7)]
    assert [row["text"] for row in rows] == ["cs-11", "cs-13"]
    for name in ("runs", "batches"):
        assert len(list(records.read_records(tmp_path / f"{name}.1-of-3.jsonl"))) == 1
    for name in FILES:
        assert list(records.read_records(tmp_path / name)) == []
    assert (
        "Shard 1 z 3: požadavků 5, různých klíčů v plánu 4, k překladu 2."
        in caplog.messages
    )


@pytest.fixture
def translated_shards(
    translate: ModuleType,
    model: SimpleNamespace,
    shard_plan: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Přeloží tentýž plán vcelku a třemi shardy.

    Returns:
        Adresář shardů B vedle běhu vcelku A.
    """
    del model, shard_plan
    assert translate.main() == 0
    other = tmp_path / "sharded"
    other.mkdir()
    (other / "requests.jsonl").write_bytes((tmp_path / "requests.jsonl").read_bytes())
    for shard in range(3):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "translate.py",
                "--workdir",
                str(other),
                "--shard",
                str(shard),
                "--shards",
                "3",
            ],
        )
        assert translate.main() == 0
    return other


def test_shards_together_equal_whole_run(
    records: ModuleType,
    model: SimpleNamespace,
    translated_shards: Path,
    tmp_path: Path,
) -> None:
    """Ruční orákulum ověřuje texty, pořadí i právě jeden výstup na klíč."""
    rows = []
    for shard, keys in enumerate([[0], [4, 7], [5]]):
        part = list(
            records.read_records(translated_shards / f"outputs.{shard}-of-3.jsonl")
        )
        assert [row["key"] for row in part] == [key(number) for number in keys]
        rows.extend(part)
    assert len(rows) == len({row["key"] for row in rows}) == 4
    assert (
        {row["key"]: row["text"] for row in rows}
        == {
            row["key"]: row["text"]
            for row in records.read_records(tmp_path / "outputs.jsonl")
        }
        == {
            key(0): "cs-10",
            key(4): "cs-11",
            key(5): "cs-12",
            key(7): "cs-13",
        }
    )
    assert model.calls == [[[10], [11], [12], [13]], [[10]], [[11], [13]], [[12]]]


def test_done_keys_come_from_all_shards(
    records: ModuleType,
    translate: ModuleType,
    model: SimpleNamespace,
    translated_shards: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Změna počtu shardů ani běh vcelku už hotové klíče neopakuje."""
    constructions = model.constructions
    for options in ([], ["--shard", "0", "--shards", "2"]):
        monkeypatch.setattr(
            sys, "argv", ["translate.py", "--workdir", str(translated_shards), *options]
        )
        assert translate.main() == 0
        assert model.constructions == constructions
    for name in ("outputs.jsonl", "outputs.0-of-2.jsonl"):
        assert list(records.read_records(translated_shards / name)) == []


@pytest.mark.usefixtures("shard_plan")
def test_other_shard_torn_tail_is_kept_and_its_records_count(
    records: ModuleType, translate: ModuleType, model: SimpleNamespace, tmp_path: Path
) -> None:
    """Cizí úplný záznam platí, cizí půlřádek se neodřízne."""
    path = tmp_path / "outputs.1-of-3.jsonl"
    content = json.dumps({"key": key(4)}) + '\n{"key": "'
    path.write_text(content, encoding="utf-8")
    assert translate.main() == 0
    assert model.calls == [[[10], [12], [13]]]
    assert path.read_bytes() == content.encode()
    assert [row["key"] for row in records.read_records(tmp_path / "outputs.jsonl")] == [
        key(number) for number in (0, 5, 7)
    ]


@pytest.mark.usefixtures("shard_plan")
def test_locked_shard_exits_without_changes(
    translate: ModuleType,
    model: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Druhý běh odmítne zámek dřív, než odřízne useknutý konec."""
    path = tmp_path / "outputs.1-of-3.jsonl"
    path.write_bytes(b'{"key"')
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--shard", "1", "--shards", "3"])
    with path.open("a", encoding="utf-8") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        assert translate.main() == 1
    assert model.constructions == 0
    assert path.read_bytes() == b'{"key"'
    assert caplog.messages == ["Shard 1 z 3 už překládá jiný běh."]
    assert caplog.records[0].exc_info is None


@pytest.mark.usefixtures("shard_plan")
def test_lock_is_held_while_translating(
    translate: ModuleType,
    model: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Druhý běh stejného shardu během generování odmítne zámek bez načtení modelu."""
    step = model.engine.step

    def checking_step() -> list:
        constructions = model.constructions
        assert translate.main() == 1
        assert model.constructions == constructions
        return step()

    monkeypatch.setattr(model.engine, "step", checking_step)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--shard", "1", "--shards", "3"])
    assert translate.main() == 0
    assert "Shard 1 z 3 už překládá jiný běh." in caplog.messages


@pytest.mark.parametrize(
    "options", [["--shard", "3", "--shards", "3"], ["--shards", "0"], ["--shard", "-1"]]
)
def test_shard_options_are_validated(
    translate: ModuleType, monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    """Neplatný index nebo počet skončí chybou CLI před čtením plánu."""
    monkeypatch.setattr(sys, "argv", ["translate.py", *options])
    with pytest.raises(SystemExit) as error:
        translate.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    ("filling", "keys", "seconds", "steps"),
    [
        ("continuous", ["B", "C", "A", "D", "E"], [2.0, 1.0, 1.0], 4),
        ("fixed", ["B", "A", "C", "D", "E"], [3.0, 1.0, 1.0], 5),
    ],
)
def test_fill_policy_orders_groups_and_times_writes(  # ruff: ignore[too-many-arguments]
    records: ModuleType,
    translate: ModuleType,
    model: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    filling: str,
    keys: list[str],
    seconds: list[float],
    steps: int,
) -> None:
    """Ruční orákulum rozlišuje doplňování, pořadí a čas skupin zápisu."""
    requests = [
        {**request(key, key, "syntetika"), "prompt_token_ids": [index]}
        for index, key in enumerate("ABCDE", 1)
    ]
    write_workdir(tmp_path, requests, [], [])
    model.steps = {1: 3}
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--batch", "2", "--fill", filling])
    assert translate.main() == 0
    assert [
        row["key"] for row in records.read_records(tmp_path / "outputs.jsonl")
    ] == keys
    batches = list(records.read_records(tmp_path / "batches.jsonl"))
    assert [row["requests"] for row in batches] == [2, 2, 1]
    assert [row["seconds"] for row in batches] == seconds
    assert model.step_count == steps
    assert next(records.read_records(tmp_path / "runs.jsonl"))["filling"] == filling


def test_interrupted_run_resumes_only_unwritten_keys(
    *,
    translate: ModuleType,
    records: ModuleType,
    model: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restart přeskočí zapsané klíče, hotové jen v paměti přeloží znovu."""
    write_workdir(
        tmp_path,
        [
            {
                **request(f"n{number}", key(number), "syntetika"),
                "id": f"n{number}",
                "prompt_token_ids": [number],
            }
            for number in range(1, 6)
        ],
        [],
        [],
    )
    model.steps = {2: 4}
    monkeypatch.setattr(
        sys, "argv", [*sys.argv, "--batch", "2", "--fill", "continuous"]
    )
    step = model.engine.step

    def interrupted_step() -> list:
        if model.step_count == 3:
            msg = "zabito"
            raise RuntimeError(msg)
        return step()

    monkeypatch.setattr(model.engine, "step", interrupted_step)
    with pytest.raises(RuntimeError, match=r"^zabito$"):
        translate.main()
    assert [row["key"] for row in records.read_records(tmp_path / "outputs.jsonl")] == [
        key(1),
        key(3),
    ]
    assert model.calls == [[[1], [2]], [[3]], [[4]]]

    model.engine = type(model.engine)()
    assert translate.main() == 0
    assert model.constructions == 2
    assert model.calls[3:] == [[[2], [4]], [[5]]]
    rows = list(records.read_records(tmp_path / "outputs.jsonl"))
    assert [row["key"] for row in rows] == [key(1), key(3), key(4), key(5), key(2)]
    assert [row["text"] for row in rows] == ["cs-1", "cs-3", "cs-4", "cs-5", "cs-2"]
    assert len(list(records.read_records(tmp_path / "runs.jsonl"))) == 2
    assert [
        row["requests"] for row in records.read_records(tmp_path / "batches.jsonl")
    ] == [2, 2, 1]


def test_translate_peak_memory_is_own_shard(
    translate: ModuleType,
    model: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    """Dva miliony velkých tokenů se do paměti nenačtou najednou."""
    write_large_plan(tmp_path)
    (tmp_path / "outputs.jsonl").unlink()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--shards", "20", "--shard", "3"])
    tracemalloc.start()
    try:
        assert translate.main() == 0
        _, peak = tracemalloc.get_traced_memory()
        record_property("peak_bytes", peak)
        assert peak < 40_000_000
    finally:
        tracemalloc.stop()
    assert model.constructions == 1
    assert len(model.calls[0]) == 1
