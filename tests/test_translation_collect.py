"""Testy sběru překladů: skládání částí a hlášení problémů po zprávách."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import pytest

from tests.support import REPOSITORY, load_script
from tests.workdir_support import collect_argv

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

SCRIPT: Final = REPOSITORY / "translation" / "collect.py"
NOTE: Final = "n1"
OTHER: Final = "n2"


@pytest.fixture
def collect(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte skript collect.

    Returns:
        Načtený modul.
    """
    return load_script(SCRIPT, monkeypatch)


def _request(request_id: str, note_id: str, source: str) -> dict[str, str]:
    return {
        "id": request_id,
        "note_id": note_id,
        "key": f"key-{request_id}",
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }


def _output(request_id: str, text: str, finish: str = "stop") -> dict[str, str]:
    return {"key": f"key-{request_id}", "text": text, "finish_reason": finish}


@dataclass(frozen=True)
class Case:
    """Originály, požadavky a výstupy jednoho běhu sběru."""

    sources: dict[str, str]
    requests: list[dict[str, str]]
    outputs: list[dict[str, str]]
    masking: str | None = None


def _run(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: Case,
) -> tuple[int, Path]:
    source = tmp_path / "en"
    source.mkdir()
    for note_id, text in case.sources.items():
        (source / f"{note_id}.txt").write_text(text, encoding="utf-8")
    workdir = tmp_path / "work"
    workdir.mkdir()
    plan: dict[str, object] = {"requests": case.requests}
    if case.masking is not None:
        plan["masking"] = case.masking
    (workdir / "requests.json").write_text(json.dumps(plan), encoding="utf-8")
    (workdir / "outputs.jsonl").write_text(
        "".join(f"{json.dumps(output)}\n" for output in case.outputs),
        encoding="utf-8",
    )
    target = tmp_path / "cs"
    argv = collect_argv(workdir, source, target)
    monkeypatch.setattr(sys, "argv", argv)
    return collect.main(), target


def _split_note() -> tuple[dict[str, str], list[dict[str, str]]]:
    source = "A\n\nB\n"
    requests = [
        _request(f"{NOTE}/1", NOTE, source),
        _request(f"{NOTE}/2", NOTE, source),
    ]
    return {NOTE: source}, requests


def test_parts_are_joined_in_request_order(
    collect: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Části se zapíšou spojené v pořadí požadavků, ne výstupů."""
    sources, requests = _split_note()
    outputs = [_output(f"{NOTE}/2", "druhá\n"), _output(f"{NOTE}/1", "první\n")]

    code, target = _run(
        collect, monkeypatch, tmp_path, Case(sources, requests, outputs)
    )

    assert code == 0
    assert (target / f"{NOTE}.txt").read_text(encoding="utf-8") == "první\n\ndruhá\n"


def test_whole_note_is_written_as_before(
    collect: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Celá zpráva s jedním požadavkem se zapíše jako dosud."""
    requests = [_request(NOTE, NOTE, "A\n")]

    code, target = _run(
        collect,
        monkeypatch,
        tmp_path,
        Case({NOTE: "A\n"}, requests, [_output(NOTE, "x \n")]),
    )

    assert code == 0
    assert (target / f"{NOTE}.txt").read_text(encoding="utf-8") == "x\n"


@pytest.mark.parametrize(
    "defect",
    [
        ("b", "length", "Uříznutý překlad"),
        ("  \n", "stop", "Prázdný překlad"),
        (
            "The patient was admitted with chest pain and shortness of breath.",
            "stop",
            "Anglický překlad",
        ),
    ],
    ids=["truncated", "empty", "english"],
)
def test_part_defect_flags_note(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    defect: tuple[str, str, str],
) -> None:
    """Vadná část vyřadí zprávu a ohlásí ji pod svým štítkem."""
    text, finish, label = defect
    sources, requests = _split_note()
    outputs = [
        _output(f"{NOTE}/1", "Pacient byl přijat s bolestí na hrudi."),
        _output(f"{NOTE}/2", text, finish),
    ]

    with caplog.at_level(logging.INFO):
        code, target = _run(
            collect, monkeypatch, tmp_path, Case(sources, requests, outputs)
        )

    assert code == 1
    assert not (target / f"{NOTE}.txt").exists()
    assert f"{label}: {NOTE}\n" in f"{caplog.text}\n"


def test_missing_part_is_reported_once_per_note(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Chybějící část se hlásí jednou za zprávu, i když chybí obě."""
    sources, requests = _split_note()

    with caplog.at_level(logging.INFO):
        code, _ = _run(collect, monkeypatch, tmp_path, Case(sources, requests, []))

    assert code == 1
    assert f"Chybí překlad: {NOTE}\n" in f"{caplog.text}\n"
    assert "Uříznutý překlad" not in caplog.text
    assert "Prázdný překlad" not in caplog.text
    assert "Anglický překlad" not in caplog.text


def test_changed_source_is_reported_once_per_note(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Změněný originál rozdělené zprávy se hlásí jednou."""
    _, requests = _split_note()
    outputs = [_output(f"{NOTE}/1", "a"), _output(f"{NOTE}/2", "b")]

    with caplog.at_level(logging.INFO):
        code, target = _run(
            collect, monkeypatch, tmp_path, Case({NOTE: "jiný\n"}, requests, outputs)
        )

    assert code == 1
    assert not (target / f"{NOTE}.txt").exists()
    assert f"Originál se od přípravy změnil: {NOTE}\n" in f"{caplog.text}\n"


def test_marker_mismatch_is_counted_over_joined_note(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Počet značek se porovnává nad celou zprávou, ne nad částmi."""
    source = "A ___\n\nB ___\n"
    requests = [
        _request(f"{NOTE}/1", NOTE, source),
        _request(f"{NOTE}/2", NOTE, source),
    ]
    outputs = [_output(f"{NOTE}/1", "a ___"), _output(f"{NOTE}/2", "b ___")]

    with caplog.at_level(logging.INFO):
        code, _ = _run(
            collect, monkeypatch, tmp_path, Case({NOTE: source}, requests, outputs)
        )

    assert code == 0
    assert "Jiný počet" not in caplog.text


def test_written_count_counts_notes(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Zapsáno X z Y počítá zprávy, ne požadavky."""
    sources, requests = _split_note()
    sources[OTHER] = "C\n"
    requests.append(_request(OTHER, OTHER, "C\n"))
    outputs = [_output(f"{NOTE}/1", "a"), _output(f"{NOTE}/2", "b")]

    with caplog.at_level(logging.INFO):
        _run(collect, monkeypatch, tmp_path, Case(sources, requests, outputs))

    assert "Zapsáno 1 z 2 překladů" in caplog.text


MASKED: Final = "[[n]]"


def test_masked_plan_writes_restored_markers(
    collect: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Maskovaný plán zapíše značky ___ i s mezerami uvnitř [[ n ]]."""
    source = "A ___ ___\n"
    requests = [_request(NOTE, NOTE, source)]

    code, target = _run(
        collect,
        monkeypatch,
        tmp_path,
        Case({NOTE: source}, requests, [_output(NOTE, "a [[2]] [[ 1 ]]")], MASKED),
    )

    assert code == 0
    assert (target / f"{NOTE}.txt").read_text(encoding="utf-8") == "a ___ ___\n"


def test_masked_plan_reports_missing_extra_and_duplicated(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Chybějící, přebývající a zdvojená čísla se hlásí po zprávách s note_id."""
    source = "A ___ ___ ___\n"
    other = "B ___ ___\n"
    requests = [_request(NOTE, NOTE, source), _request(OTHER, OTHER, other)]
    outputs = [
        _output(NOTE, "a [[1]] [[1]] [[4]]"),
        _output(OTHER, "b [[1]] [[2]]"),
    ]

    with caplog.at_level(logging.INFO):
        code, target = _run(
            collect,
            monkeypatch,
            tmp_path,
            Case({NOTE: source, OTHER: other}, requests, outputs, MASKED),
        )

    assert code == 1
    assert (target / f"{NOTE}.txt").exists()
    assert f"Chybí značky [[n]]: {NOTE} (2, 3)" in caplog.text
    assert f"Značky [[n]] navíc: {NOTE} (4)" in caplog.text
    assert f"Zdvojené značky [[n]]: {NOTE} (1)" in caplog.text
    assert OTHER not in caplog.text


def test_unmasked_plan_keeps_numbered_text(
    collect: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nemaskovaný plán nechá [[1]] v textu beze změny."""
    requests = [_request(NOTE, NOTE, "A\n")]

    code, target = _run(
        collect,
        monkeypatch,
        tmp_path,
        Case({NOTE: "A\n"}, requests, [_output(NOTE, "x [[1]]")]),
    )

    assert code == 0
    assert (target / f"{NOTE}.txt").read_text(encoding="utf-8") == "x [[1]]\n"


def test_masked_marker_count_is_compared_after_restore(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Počet ___ se porovnává až po obnově, takže [[1]] [[1]] sedí na dvě značky."""
    source = "A ___ ___\n"
    requests = [_request(NOTE, NOTE, source)]

    with caplog.at_level(logging.INFO):
        code, _ = _run(
            collect,
            monkeypatch,
            tmp_path,
            Case({NOTE: source}, requests, [_output(NOTE, "a [[1]] [[1]]")], MASKED),
        )

    assert code == 1
    assert f"Zdvojené značky [[n]]: {NOTE} (1)" in caplog.text
    assert "Jiný počet značek ___" not in caplog.text


def test_unknown_masking_is_refused_before_writing(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Neznámá hodnota masking vrátí 1 a nic nezapíše."""
    requests = [_request(NOTE, NOTE, "A\n")]

    with caplog.at_level(logging.INFO):
        code, target = _run(
            collect,
            monkeypatch,
            tmp_path,
            Case({NOTE: "A\n"}, requests, [_output(NOTE, "x")], "[X]"),
        )

    assert code == 1
    assert not target.exists()
    assert "Neznámé maskování" in caplog.text


@pytest.mark.parametrize("masked", [True, False])
def test_assemble_counts_truncated_empty_and_placeholders(
    collect: ModuleType, *, masked: bool
) -> None:
    """Složení počítá vady i u překladu, který by brána collect odmítla."""
    assembled = collect.assemble(
        [
            {"text": "Ahoj [[1]]", "finish_reason": "length"},
            {"text": "  ", "finish_reason": "stop"},
            {"text": "", "finish_reason": "stop"},
        ],
        "Hi ___ and ___\n",
        masked=masked,
    )
    assert assembled.text == ("Ahoj ___\n" if masked else "Ahoj [[1]]\n")
    assert assembled.source_chars == 15
    assert assembled.truncated_parts == 1
    assert assembled.empty_parts == 2
    assert assembled.untranslated_parts == 0
    if masked:
        assert assembled.placeholders.missing == (2,)
        assert assembled.placeholders.extra == ()
        assert assembled.placeholders.duplicated == ()
    else:
        assert assembled.placeholders is None


def test_assemble_normalizes_source_length(collect: ModuleType) -> None:
    """Zdroj s délkou 18 má po normalizaci délku 15 znaků."""
    assert (
        collect.assemble(
            [{"text": "x", "finish_reason": "stop"}],
            "Hi ___ and ___  \n\n",
            masked=False,
        ).source_chars
        == 15
    )


def test_note_with_two_defective_parts_is_listed_once(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Dvě anglické části označí zprávu právě jednou."""
    sources, requests = _split_note()
    outputs = [
        _output(f"{NOTE}/1", "The patient was admitted with chest pain."),
        _output(f"{NOTE}/2", "Discharged home in stable condition."),
    ]
    code, target = _run(
        collect, monkeypatch, tmp_path, Case(sources, requests, outputs)
    )
    assert code == 1
    assert not (target / "n1.txt").exists()
    assert f"Anglický překlad: {NOTE}\n" in f"{caplog.text}\n"


def test_empty_part_is_not_reported_as_english(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Prázdný výstup nemá anglický jazyk."""
    _run(
        collect,
        monkeypatch,
        tmp_path,
        Case(
            {NOTE: "A"},
            [_request(NOTE, NOTE, "A")],
            [_output(NOTE, "  ")],
        ),
    )
    assert "Prázdný překlad: n1" in caplog.text
    assert "Anglický překlad" not in caplog.text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Pacient byl přijat s bolestí na hrudi a dušností.", False),
        ("PACIENT BYL PŘIJAT S BOLESTÍ NA HRUDI A DUŠNOSTÍ.", False),
        ("PATIENT WAS ADMITTED WITH CHEST PAIN AND SHORTNESS OF BREATH.", True),
        ("Allergies:\nPenicillin", True),
        ("Alergie:\nPenicilin", False),
        (
            "Discharge Medications:\n1. Aspirin 81 mg PO DAILY\n2. Metoprolol tartrate 25 mg PO BID\n",
            True,
        ),
        ("WBC 12.3 Hgb 10.1 Plt 250 Na 138 K 4.1", False),
        ("[[1]] [[2]]\n[[3]]", False),
        ("", False),
    ],
)
def test_untranslated(collect: ModuleType, text: str, *, expected: bool) -> None:
    """Známý jazyk a nejednoznačné texty rozhodnou podle protokolu."""
    assert collect.untranslated({"text": text}) is expected


@pytest.mark.parametrize(("language", "expected"), [("cs", False), ("en", True)])
def test_synthetic_corpus_language_is_detected(
    collect: ModuleType, language: str, *, expected: bool
) -> None:
    """Jazyk všech syntetických zpráv je známý z jejich konstrukce."""
    paths = sorted((REPOSITORY / "resources/synthetic" / language).glob("*.txt"))
    assert paths
    for path in paths:
        assert (
            collect.untranslated({"text": path.read_text(encoding="utf-8")}) is expected
        ), path.name


def test_assemble_counts_untranslated_part(collect: ModuleType) -> None:
    """Složení započte jednu anglickou část plánu."""
    assembled = collect.assemble(
        [{"text": "Allergies:\nPenicillin", "finish_reason": "stop"}],
        "Allergies:\nPenicillin",
        masked=False,
    )
    assert assembled.untranslated_parts == 1
