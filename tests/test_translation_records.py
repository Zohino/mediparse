"""Formát souborů překladu a čtení během zápisu cizího shardu."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType


@pytest.mark.parametrize("tail", [b'{"key": "b', '{"key": "č'.encode()[:-1]])
def test_read_records_ignores_incomplete_last_line(
    records: ModuleType, tmp_path: Path, tail: bytes
) -> None:
    """Neukončený záznam se zatím nečte ani s useknutým vícebajtovým znakem."""
    path = tmp_path / "outputs.jsonl"
    path.write_bytes(b'{"key": "a"}\n' + tail)
    assert list(records.read_records(path)) == [{"key": "a"}]


def test_record_files_finds_whole_and_shard_files(
    records: ModuleType, tmp_path: Path
) -> None:
    """Zálohy a podobně pojmenované soubory mezi výstupy nepatří."""
    for name in (
        "outputs.jsonl",
        "outputs.1-of-3.jsonl",
        "outputs.0-of-3.jsonl",
        "outputs.jsonl.bak",
        "outputs-old.jsonl",
    ):
        (tmp_path / name).touch()
    assert records.record_files(tmp_path, "outputs.jsonl") == [
        tmp_path / "outputs.jsonl",
        tmp_path / "outputs.0-of-3.jsonl",
        tmp_path / "outputs.1-of-3.jsonl",
    ]


def test_shard_file_names(records: ModuleType, tmp_path: Path) -> None:
    """Jeden shard zachová jména pilotů, více shardů nese index i počet."""
    assert records.shard_file(tmp_path, "runs.jsonl", 0, 1) == tmp_path / "runs.jsonl"
    assert (
        records.shard_file(tmp_path, "runs.jsonl", 2, 13)
        == tmp_path / "runs.2-of-13.jsonl"
    )


def test_record_files_sorts_shards_lexicographically(
    records: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pořadí shardů nezávisí na pořadí adresářových položek ani číselné hodnotě."""
    for name in (
        "outputs.jsonl",
        "outputs.2-of-3.jsonl",
        "outputs.10-of-11.jsonl",
        "outputs.0-of-3.jsonl",
    ):
        (tmp_path / name).touch()
    glob = type(tmp_path).glob
    monkeypatch.setattr(
        type(tmp_path),
        "glob",
        lambda path, pattern: iter(sorted(glob(path, pattern), reverse=True)),
    )
    assert records.record_files(tmp_path, "outputs.jsonl") == [
        tmp_path / "outputs.jsonl",
        tmp_path / "outputs.0-of-3.jsonl",
        tmp_path / "outputs.10-of-11.jsonl",
        tmp_path / "outputs.2-of-3.jsonl",
    ]


def test_reads_missing_outputs_as_empty(records: ModuleType, tmp_path: Path) -> None:
    """Bez výstupů z dřívějšího běhu nezbývá nic přeskočit."""
    assert list(records.read_records(tmp_path / "outputs.jsonl")) == []


def test_read_keeps_record_order(records: ModuleType, tmp_path: Path) -> None:
    """Záznamy se vrací v pořadí řádků, prázdné a mezerové řádky se přeskočí."""
    path = tmp_path / "outputs.jsonl"
    path.write_text('{"key": "b"}\n\n   \n{"key": "a"}\n', encoding="utf-8")

    assert [record["key"] for record in list(records.read_records(path))] == ["b", "a"]


def test_record_lines_report_offsets_of_complete_lines(
    records: ModuleType, tmp_path: Path
) -> None:
    """Posuny zahrnují i přeskočený prázdný řádek."""
    path = tmp_path / "outputs.jsonl"
    path.write_bytes(b'{"a":1}\n\n{"a":2}\n{"a":3')
    assert list(records.record_lines(path)) == [(0, b'{"a":1}\n'), (9, b'{"a":2}\n')]


def test_plan_requests_skip_empty_lines(records: ModuleType, tmp_path: Path) -> None:
    """Prázdné a mezerové řádky mezi požadavky nenesou záznam."""
    (tmp_path / "requests.jsonl").write_text(
        '{}\n{"id": "n1"}\n\n   \n{"id": "n2"}\n', encoding="utf-8"
    )
    assert list(records.plan_requests(tmp_path)) == [{"id": "n1"}, {"id": "n2"}]
