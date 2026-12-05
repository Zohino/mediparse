"""Soubory shardů, záznamy, otisk výstupů a proud plánu pracovního adresáře překladu."""

from __future__ import annotations

import hashlib
import json
import tracemalloc
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_run import TranslationBatch
from mediparse.infrastructure.translation_workdir import (
    TranslationRequest,
    note_parts,
    outputs_sha256,
    read_plan,
    read_records,
    record_files,
)
from tests.workdir_support import (
    FIRST_START,
    LAST_START,
    PROBE_START,
    batch_line,
    output,
    request,
    write_large_plan,
    write_workdir,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_note_parts_keep_plan_order_and_latest_key(tmp_path: Path) -> None:
    """Pozdější řádek vyhraje, pořadí zpráv a částí určuje plán."""
    requests = [
        request("b", "b1", "x"),
        request("b", "b2", "x"),
        request("a", "a", "x"),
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
    found = list(
        note_parts(
            tmp_path, [TranslationRequest.model_validate(record) for record in requests]
        )
    )
    assert [group[0].note_id for group, _ in found] == ["b", "a"]
    assert [[o.text for o in parts] for _, parts in found] == [
        ["první", "druhá"],
        ["jiná"],
    ]


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (
            '{"key":"private-key","run":"2026-10-07T17:21:12+00:00","private":"private-text"}',
            r"outputs\.jsonl",
        ),
        ("", "Chybí výstup překladu pro požadavek"),
    ],
)
def test_note_parts_refuse_missing_text_or_key_without_contents(
    tmp_path: Path, content: str, reason: str
) -> None:
    """Chyba neobsahuje identifikátor ani obsah chybného řádku."""
    (tmp_path / "outputs.jsonl").write_text(content, encoding="utf-8")
    with pytest.raises(InvalidInputError, match=reason) as error:
        list(
            note_parts(
                tmp_path,
                [
                    TranslationRequest(
                        note_id="private-note",
                        key="private-key",
                        source_sha256="a" * 64,
                    )
                ],
            )
        )
    assert "private" not in str(error.value)


def test_note_parts_accept_consistent_hashes(tmp_path: Path) -> None:
    """Části téže zprávy musejí sdílet otisk zdroje."""
    requests = [
        TranslationRequest(note_id="private-note", key=key, source_sha256="a" * 64)
        for key in ("k1", "k2")
    ]
    write_workdir(
        tmp_path, [], [], [output(key, "x", LAST_START) for key in ("k1", "k2")]
    )
    groups = list(note_parts(tmp_path, requests))
    assert len(groups) == 1
    assert [part.text for part in groups[0][1]] == ["x", "x"]


def test_note_parts_refuse_inconsistent_hashes_without_note_id(tmp_path: Path) -> None:
    """Odmítnutí různých otisků neprozradí identifikátor zprávy."""
    write_workdir(
        tmp_path, [], [], [output("k1", "a", LAST_START), output("k2", "b", LAST_START)]
    )
    requests = [
        TranslationRequest(note_id="private-note", key=key, source_sha256=digest)
        for key, digest in (("k1", "a" * 64), ("k2", "b" * 64))
    ]
    with pytest.raises(InvalidInputError, match="stejný otisk zdroje") as error:
        list(note_parts(tmp_path, requests))
    assert "private-note" not in str(error.value)


def test_note_parts_rejects_note_split_in_plan(tmp_path: Path) -> None:
    """Zpráva smí tvořit jen jednu souvislou skupinu."""
    rows = [request(n, n, "x") for n in ("b", "a", "b")]
    write_workdir(tmp_path, rows, [], [output(n, "x", LAST_START) for n in ("a", "b")])
    with pytest.raises(InvalidInputError, match="rozdělena do více skupin"):
        list(note_parts(tmp_path, map(TranslationRequest.model_validate, rows)))


def test_note_parts_streams_without_loading_outputs(tmp_path: Path) -> None:
    """Index drží jen pozice, nikoli celý text výstupů."""
    write_large_plan(tmp_path, output_text="x" * 1_000_000)
    tracemalloc.start()
    try:
        _, requests = read_plan(tmp_path, TranslationRequest)
        count = sum(1 for _ in note_parts(tmp_path, requests))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert count == 20
    assert peak < (tmp_path / "outputs.jsonl").stat().st_size / 4


def test_record_files_take_base_then_shards_in_name_order(tmp_path: Path) -> None:
    """Základ předchází shardům a cizí soubory se nečtou."""
    for name in (
        "outputs.jsonl",
        "outputs.1-of-2.jsonl",
        "outputs.0-of-2.jsonl",
        "outputs.jsonl.tmp",
        "runs.0-of-2.jsonl",
    ):
        (tmp_path / name).touch()
    assert record_files(tmp_path, "outputs.jsonl") == [
        tmp_path / "outputs.jsonl",
        tmp_path / "outputs.0-of-2.jsonl",
        tmp_path / "outputs.1-of-2.jsonl",
    ]
    assert record_files(tmp_path, "runs.jsonl") == [tmp_path / "runs.0-of-2.jsonl"]


def test_record_files_without_any_file_is_invalid_input(tmp_path: Path) -> None:
    """Chybějící základ i shardy jsou chybný vstup."""
    with pytest.raises(InvalidInputError):
        record_files(tmp_path, "runs.jsonl")


def test_note_parts_take_shard_over_base_and_read_every_shard(tmp_path: Path) -> None:
    """Pozdější shard přepíše základ podle pořadí producenta."""
    requests = [request("a", "k1", "x"), request("b", "k2", "x")]
    for name, row in (
        ("outputs.jsonl", output("k1", "stará", LAST_START)),
        ("outputs.0-of-2.jsonl", output("k1", "nová", LAST_START)),
        ("outputs.1-of-2.jsonl", output("k2", "druhá", LAST_START)),
    ):
        (tmp_path / name).write_text(json.dumps(row), encoding="utf-8")
    found = list(
        note_parts(tmp_path, [TranslationRequest.model_validate(r) for r in requests])
    )
    assert {group[0].note_id: [o.text for o in parts] for group, parts in found} == {
        "a": ["nová"],
        "b": ["druhá"],
    }


def test_read_records_join_base_and_shards_in_file_order(tmp_path: Path) -> None:
    """Dávky ze všech souborů zachovají pořadí souborů."""
    for name, start, count in (
        ("batches.jsonl", PROBE_START, 1),
        ("batches.0-of-2.jsonl", FIRST_START, 2),
        ("batches.1-of-2.jsonl", LAST_START, 3),
    ):
        (tmp_path / name).write_text(
            json.dumps(batch_line(start, count)), encoding="utf-8"
        )
    assert [
        b.requests for b in read_records(tmp_path, "batches.jsonl", TranslationBatch)
    ] == [1, 2, 3]


def test_outputs_sha256_lists_every_output_file(tmp_path: Path) -> None:
    """Otisk odpovídá ručnímu seznamu sha256sum seřazenému podle jména."""
    (tmp_path / "outputs.jsonl").write_bytes(b"a\n")
    (tmp_path / "outputs.0-of-2.jsonl").write_bytes(b"b\n")
    assert (
        outputs_sha256(tmp_path)
        == hashlib.sha256(
            (
                hashlib.sha256(b"b\n").hexdigest()
                + "  outputs.0-of-2.jsonl\n"
                + hashlib.sha256(b"a\n").hexdigest()
                + "  outputs.jsonl\n"
            ).encode()
        ).hexdigest()
    )


def test_read_plan_streams_requests_without_loading_file(tmp_path: Path) -> None:
    """Proud drží výrazně méně než čtvrtinu velkého plánu."""
    write_large_plan(tmp_path)
    path = tmp_path / "requests.jsonl"
    tracemalloc.start()
    try:
        _, requests = read_plan(tmp_path, TranslationRequest)
        count = sum(1 for _ in requests)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert count == 20
    assert peak < path.stat().st_size / 4


def test_read_plan_invalid_request_line_is_invalid_input_while_iterating(
    tmp_path: Path,
) -> None:
    """Chybný požadavek selže až při iteraci bez vyzrazení jiných polí."""
    write_workdir(
        tmp_path,
        [
            request("private-note", "k1", "x"),
            {
                **request("private-second", "k2", "x"),
                "key": ["private-key"],
            },
        ],
        [],
        [],
    )
    _, requests = read_plan(tmp_path, TranslationRequest)
    with pytest.raises(
        InvalidInputError, match=r"requests\.jsonl neodpovídá schématu"
    ) as error:
        list(requests)
    assert "private" not in str(error.value)


def test_read_plan_skips_blank_and_whitespace_only_lines(tmp_path: Path) -> None:
    """Prázdné řádky mezi požadavky nenesou záznamy."""
    write_workdir(tmp_path, [request("a", "k1", "x"), request("b", "k2", "x")], [], [])
    path = tmp_path / "requests.jsonl"
    header, first, second = path.read_text(encoding="utf-8").splitlines()
    path.write_text(f"{header}\n{first}\n\n   \n{second}\n", encoding="utf-8")

    _, requests = read_plan(tmp_path, TranslationRequest)

    assert [item.key for item in requests] == ["k1", "k2"]
