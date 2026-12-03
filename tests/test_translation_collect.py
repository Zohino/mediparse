"""Testy sběru překladů: skládání částí a hlášení problémů po zprávách."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal

import pytest

from tests.support import REPOSITORY, load_script
from tests.workdir_support import (
    Record,
    collect_argv,
    request,
    spoil_part_facts,
    write_part_facts,
)

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

SCRIPT: Final = REPOSITORY / "translation" / "collect.py"
NOTE: Final = "n1"
OTHER: Final = "n2"
MASKED: Final = "[[n]]"


@pytest.fixture
def collect(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte skript collect.

    Returns:
        Načtený modul.
    """
    return load_script(SCRIPT, monkeypatch)


def _output(request_id: str, text: str, finish: str = "stop") -> dict[str, str]:
    return {"key": f"key-{request_id}", "text": text, "finish_reason": finish}


@dataclass(frozen=True)
class Case:
    """Originály, požadavky a výstupy jednoho běhu sběru."""

    sources: dict[str, str]
    requests: list[Record]
    outputs: list[dict[str, str]]
    masking: str | None = MASKED
    markers: dict[str, int] = field(default_factory=dict)
    content_chars: dict[str, int] = field(default_factory=dict)


def _write_case(tmp_path: Path, case: Case) -> tuple[Path, Path, Path]:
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
    write_part_facts(
        workdir,
        {
            str(item["id"]): case.markers.get(str(item["id"]), 0)
            for item in case.requests
        },
        case.content_chars,
    )
    (workdir / "outputs.jsonl").write_text(
        "".join(f"{json.dumps(output)}\n" for output in case.outputs),
        encoding="utf-8",
    )
    target = tmp_path / "cs"
    return workdir, source, target


def _run(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: Case,
) -> tuple[int, Path]:
    workdir, source, target = _write_case(tmp_path, case)
    argv = collect_argv(workdir, source, target)
    monkeypatch.setattr(sys, "argv", argv)
    return collect.main(), target


def _split_note(source: str = "A\n\nB\n") -> tuple[dict[str, str], list[Record]]:
    requests = [
        request(NOTE, f"key-{NOTE}/1", source, request_id=f"{NOTE}/1"),
        request(NOTE, f"key-{NOTE}/2", source, request_id=f"{NOTE}/2"),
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
    requests = [request(NOTE, f"key-{NOTE}", "A\n")]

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
        (
            "b",
            "length",
            "Uříznutý překlad",
            "Pacient byl přijat s bolestí na hrudi.\n\nb\n",
        ),
        ("  \n", "stop", "Prázdný překlad", "Pacient byl přijat s bolestí na hrudi.\n"),
        (
            "The patient was admitted with chest pain and shortness of breath.",
            "stop",
            "Anglický překlad",
            "Pacient byl přijat s bolestí na hrudi.\n\nThe patient was admitted with chest pain and shortness of breath.\n",
        ),
    ],
    ids=["truncated", "empty", "english"],
)
def test_part_defect_flags_note(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    defect: tuple[str, str, str, str],
) -> None:
    """Vadná část odloží celou zprávu do karantény a ohlásí ID části."""
    text, finish, label, expected = defect
    sources, requests = _split_note()
    outputs = [
        _output(f"{NOTE}/1", "Pacient byl přijat s bolestí na hrudi."),
        _output(f"{NOTE}/2", text, finish),
    ]

    with caplog.at_level(logging.INFO):
        code, target = _run(
            collect, monkeypatch, tmp_path, Case(sources, requests, outputs)
        )

    assert code == 0
    assert not (target / f"{NOTE}.txt").exists()
    quarantine = tmp_path / "work/quarantine"
    assert (quarantine / "n1.txt").read_text(encoding="utf-8") == expected
    assert json.loads((quarantine / "defects.json").read_text(encoding="utf-8")) == {
        "n1": {label: ["n1/2"]}
    }
    assert any(
        record.levelno == logging.WARNING and record.getMessage() == f"{label}: n1/2"
        for record in caplog.records
    )
    assert not any(record.levelno == logging.ERROR for record in caplog.records)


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
    assert not (tmp_path / "work/quarantine/n1.txt").exists()
    assert (
        json.loads(
            (tmp_path / "work/quarantine/defects.json").read_text(encoding="utf-8")
        )
        == {}
    )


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


def test_matching_part_markers_are_not_reported(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Shodné počty značek částí se nehlásí."""
    sources, requests = _split_note("A ___\n\nB ___\n")
    outputs = [_output(f"{NOTE}/1", "a [[1]]"), _output(f"{NOTE}/2", "b [[2]]")]

    with caplog.at_level(logging.INFO):
        code, _ = _run(
            collect,
            monkeypatch,
            tmp_path,
            Case(sources, requests, outputs, markers={"n1/1": 1, "n1/2": 1}),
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
    requests.append(request(OTHER, f"key-{OTHER}", "C\n"))
    outputs = [_output(f"{NOTE}/1", "a"), _output(f"{NOTE}/2", "b")]

    with caplog.at_level(logging.INFO):
        _run(collect, monkeypatch, tmp_path, Case(sources, requests, outputs))

    assert "Zapsáno 1 z 2 překladů" in caplog.text


def test_masked_plan_writes_restored_markers(
    collect: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Maskovaný plán zapíše značky ___ i s mezerami uvnitř [[ n ]]."""
    source = "A ___ ___\n"
    requests = [request(NOTE, f"key-{NOTE}", source)]

    code, target = _run(
        collect,
        monkeypatch,
        tmp_path,
        Case(
            {NOTE: source},
            requests,
            [_output(NOTE, "a [[2]] [[ 1 ]]")],
            markers={NOTE: 2},
        ),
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
    requests = [
        request(NOTE, f"key-{NOTE}", source),
        request(OTHER, f"key-{OTHER}", other),
    ]
    outputs = [
        _output(NOTE, "a [[1]] [[1]] [[4]]"),
        _output(OTHER, "b [[1]] [[2]]"),
    ]

    with caplog.at_level(logging.INFO):
        code, target = _run(
            collect,
            monkeypatch,
            tmp_path,
            Case(
                {NOTE: source, OTHER: other},
                requests,
                outputs,
                markers={NOTE: 3, OTHER: 2},
            ),
        )

    assert code == 0
    assert (target / f"{NOTE}.txt").exists()
    assert f"Chybí značky [[n]]: {NOTE} (2, 3)" in caplog.text
    assert f"Značky [[n]] navíc: {NOTE} (4)" in caplog.text
    assert f"Zdvojené značky [[n]]: {NOTE} (1)" in caplog.text
    assert OTHER not in caplog.text


def test_unmasked_plan_is_refused(
    collect: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nemaskovaný plán se odmítne před zápisem."""
    requests = [request(NOTE, f"key-{NOTE}", "A\n")]

    code, target = _run(
        collect,
        monkeypatch,
        tmp_path,
        Case({NOTE: "A\n"}, requests, [_output(NOTE, "x [[1]]")], None),
    )

    assert code == 1
    assert not target.exists()


def test_masked_marker_count_is_compared_after_restore(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Počet ___ se porovnává až po obnově, takže [[1]] [[1]] sedí na dvě značky."""
    source = "A ___ ___\n"
    requests = [request(NOTE, f"key-{NOTE}", source)]

    with caplog.at_level(logging.INFO):
        code, _ = _run(
            collect,
            monkeypatch,
            tmp_path,
            Case(
                {NOTE: source},
                requests,
                [_output(NOTE, "a [[1]] [[1]]")],
                markers={NOTE: 2},
            ),
        )

    assert code == 0
    assert f"Zdvojené značky [[n]]: {NOTE} (1)" in caplog.text
    assert "Jiný počet značek ___" not in caplog.text


def test_unknown_masking_is_refused_before_writing(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Neznámá hodnota masking vrátí 1 a nic nezapíše."""
    requests = [request(NOTE, f"key-{NOTE}", "A\n")]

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


def test_assemble_counts_truncated_empty_and_placeholders(collect: ModuleType) -> None:
    """Složení počítá vady i u překladu, který by brána collect odmítla."""
    assembled = collect.assemble(
        [
            {"text": "Ahoj [[1]]", "finish_reason": "length"},
            {"text": "  ", "finish_reason": "stop"},
            {"text": "", "finish_reason": "stop"},
        ],
        "Hi ___ and ___\n",
        parts=[
            {"markers": 1, "content_chars": 1},
            {"markers": 1, "content_chars": 1},
            {"markers": 0, "content_chars": 1},
        ],
    )
    assert assembled.text == "Ahoj ___\n"
    assert assembled.source_chars == 15
    assert assembled.truncated_parts == 1
    assert assembled.empty_parts == 2
    assert assembled.untranslated_parts == 0
    assert assembled.placeholders.missing == (2,)
    assert assembled.placeholders.extra == ()
    assert assembled.placeholders.duplicated == ()


def test_assemble_normalizes_source_length(collect: ModuleType) -> None:
    """Zdroj s délkou 18 má po normalizaci délku 15 znaků."""
    assert (
        collect.assemble(
            [{"text": "x", "finish_reason": "stop"}],
            "Hi ___ and ___  \n\n",
            parts=[{"markers": 0, "content_chars": 1}],
        ).source_chars
        == 15
    )


def test_note_with_two_defective_parts_is_listed_once(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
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
    assert code == 0
    assert not (target / "n1.txt").exists()
    assert json.loads(
        (tmp_path / "work/quarantine/defects.json").read_text(encoding="utf-8")
    ) == {"n1": {"Anglický překlad": ["n1/1", "n1/2"]}}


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
            [request(NOTE, f"key-{NOTE}", "A")],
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
        parts=[{"markers": 0, "content_chars": 1}],
    )
    assert assembled.untranslated_parts == 1


@pytest.mark.parametrize(
    "invalid",
    [
        "missing",
        "digest",
        "ids",
        {},
        {"markers": 0},
        {"content_chars": 1},
        *[{"markers": value, "content_chars": 1} for value in (None, 1.5, "1", True)],
        *[{"markers": 0, "content_chars": value} for value in (None, 1.5, "1", True)],
    ],
)
def test_plan_without_valid_part_facts_is_refused(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    invalid: Literal["missing", "digest", "ids"] | dict[str, object],
) -> None:
    """Chybějící, cizí či neúplná fakta odmítnou plán bez tracebacku."""
    sources, requests = _split_note()
    workdir, source, target = _write_case(
        tmp_path,
        Case(sources, requests, [_output("n1/1", "první"), _output("n1/2", "druhá")]),
    )
    if isinstance(invalid, str):
        spoil_part_facts(workdir, invalid)
    else:
        path = workdir / "parts.json"
        facts = json.loads(path.read_text(encoding="utf-8"))
        facts["parts"]["n1/1"] = invalid
        path.write_text(json.dumps(facts), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", collect_argv(workdir, source, target))
    assert collect.main() == 1
    assert not target.exists()
    assert "Fakta o částech (parts.json) chybí nebo nepatří k plánu" in caplog.text


def test_part_marker_mismatch_is_reported_per_part(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Kompenzované vady částí se ohlásí, zpráva se přesto zapíše."""
    sources, requests = _split_note("A ___\n\nB ___\n")
    outputs = [_output("n1/1", "a [[1]] [[1]]"), _output("n1/2", "b")]
    code, target = _run(
        collect,
        monkeypatch,
        tmp_path,
        Case(sources, requests, outputs, markers={"n1/1": 1, "n1/2": 1}),
    )
    assert code == 0
    assert (target / "n1.txt").read_text(encoding="utf-8") == "a ___ ___\n\nb\n"
    assert "Jiný počet značek ___ v části než ve vstupu: n1/1, n1/2" in caplog.text
    assert all(
        record.levelno == logging.WARNING
        for record in caplog.records
        if "značk" in record.message
    )


def test_masked_part_includes_literal_blank(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Doslovná značka se počítá stejně jako obnovená."""
    source = "A ___ ___\n"
    code, _ = _run(
        collect,
        monkeypatch,
        tmp_path,
        Case(
            {NOTE: source},
            [request(NOTE, "key-n1", source)],
            [_output(NOTE, "a [[1]] ___")],
            markers={NOTE: 2},
        ),
    )
    assert code == 0
    assert "Jiný počet" not in caplog.text
    assert "Chybí značky [[n]]: n1 (2)" in caplog.text


def test_assemble_counts_marker_mismatched_parts(collect: ModuleType) -> None:
    """Chybějící značka označí index druhé části."""
    assembled = collect.assemble(
        [{"text": text, "finish_reason": "stop"} for text in ("[[1]]", "x")],
        "___ ___",
        parts=[{"markers": 1, "content_chars": 1}, {"markers": 1, "content_chars": 1}],
    )
    assert assembled.mismatched_marker_parts == (1,)


@pytest.mark.parametrize(
    ("repetitions", "ratio", "outliers"),
    [(17, 0.85, (0,)), (18, 0.9, ()), (32, 1.6, ()), (33, 1.65, (0,))],
)
def test_assemble_flags_content_ratio_outside_range(
    collect: ModuleType, repetitions: int, ratio: float, outliers: tuple[int, ...]
) -> None:
    """Ruční poměry včetně mezí rozliší varování na obou mezích."""
    note = collect.assemble(
        [_output(NOTE, "pacient " * repetitions)],
        "patient " * 20,
        parts=[{"markers": 0, "content_chars": 140}],
    )
    assert note.content_ratios == (ratio,)
    assert note.content_outlier_indices == outliers


@pytest.mark.parametrize(
    ("source_content", "ratios", "outliers"),
    [(99, (), ()), (100, (0.35,), (0,))],
)
def test_short_part_content_is_not_checked(
    collect: ModuleType,
    source_content: int,
    ratios: tuple[float, ...],
    outliers: tuple[int, ...],
) -> None:
    """Práh sto znaků včetně chrání krátké části před falešným varováním."""
    note = collect.assemble(
        [_output(NOTE, "pacient " * 5)],
        "x" * source_content,
        parts=[{"markers": 0, "content_chars": source_content}],
    )
    assert note.content_ratios == ratios
    assert note.content_outlier_indices == outliers


def test_content_outlier_is_reported_per_part(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Vybočující první část se ohlásí, obě části se zapíšou s exit nula."""
    sources, requests = _split_note("patient " * 40)
    code, target = _run(
        collect,
        monkeypatch,
        tmp_path,
        Case(
            sources,
            requests,
            [_output("n1/1", "pacient " * 17), _output("n1/2", "pacient " * 20)],
            content_chars={"n1/1": 140, "n1/2": 140},
        ),
    )
    assert code == 0
    assert (target / "n1.txt").read_text(encoding="utf-8") == (
        ("pacient " * 17).strip() + "\n\n" + "pacient " * 20
    ).strip() + "\n"
    assert [
        record.getMessage()
        for record in caplog.records
        if "Poměr obsahu" in record.getMessage()
    ] == ["Poměr obsahu části mimo rozmezí: n1/1"]


@pytest.mark.parametrize(
    ("text", "finish"),
    [("", "stop"), ("pacient " * 5, "length"), ("patient " * 20, "stop")],
)
def test_defective_part_content_is_not_checked(
    collect: ModuleType,
    text: str,
    finish: str,
) -> None:
    """Prázdná, uříznutá ani anglická část neurčuje meze platných překladů."""
    note = collect.assemble(
        [_output(NOTE, text, finish)],
        "patient " * 20,
        parts=[{"markers": 0, "content_chars": 140}],
    )
    assert note.content_ratios == ()
    assert note.content_outlier_indices == ()


def test_part_facts_default_content_for_missing_id(tmp_path: Path) -> None:
    """Neúplná mapa obsahu zachová vlastní hodnotu a doplní výchozí jedničku."""
    (tmp_path / "requests.json").write_text("{}", encoding="utf-8")
    write_part_facts(tmp_path, {"n1/1": 0, "n1/2": 2}, {"n1/1": 140})
    facts = json.loads((tmp_path / "parts.json").read_text(encoding="utf-8"))
    assert facts["parts"] == {
        "n1/1": {"markers": 0, "content_chars": 140},
        "n1/2": {"markers": 2, "content_chars": 1},
    }


def _mixed_quarantine_case() -> Case:
    sources, requests = _split_note()
    sources[OTHER] = "C\n"
    requests.append(request(OTHER, "key-n2", "C\n"))
    return Case(
        sources,
        requests,
        [
            _output("n1/1", "první"),
            _output("n1/2", "b", "length"),
            _output("n2", "druhá"),
        ],
    )


def test_quarantine_keeps_good_notes_and_records_none_for_them(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Čistá zpráva se zapíše do korpusu a v karanténě není."""
    code, target = _run(collect, monkeypatch, tmp_path, _mixed_quarantine_case())
    assert code == 0
    assert (target / "n2.txt").exists()
    assert not (target / "n1.txt").exists()
    quarantine = tmp_path / "work/quarantine"
    assert set(
        json.loads((quarantine / "defects.json").read_text(encoding="utf-8"))
    ) == {"n1"}
    assert not (quarantine / "n2.txt").exists()
    assert "V karanténě 1 zpráv" in caplog.text


def test_clean_run_writes_empty_defects(
    collect: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Čistý běh vytvoří i prázdný autoritativní seznam vad."""
    sources, requests = _split_note()
    code, _ = _run(
        collect,
        monkeypatch,
        tmp_path,
        Case(sources, requests, [_output("n1/1", "první"), _output("n1/2", "druhá")]),
    )
    assert code == 0
    assert (
        json.loads(
            (tmp_path / "work/quarantine/defects.json").read_text(encoding="utf-8")
        )
        == {}
    )


def test_quarantined_note_already_in_corpus_is_refused(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Kolize karantény s korpusem odmítne celý sběr bez zápisu."""
    workdir, source, target = _write_case(tmp_path, _mixed_quarantine_case())
    target.mkdir()
    (target / "n1.txt").write_text("starý\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", collect_argv(workdir, source, target))
    assert collect.main() == 1
    assert (target / "n1.txt").read_text(encoding="utf-8") == "starý\n"
    assert not (target / "n2.txt").exists()
    quarantine = workdir / "quarantine"
    assert not quarantine.exists() or not list(quarantine.iterdir())
    assert "Zpráva v karanténě už je v korpusu, odstraňte ji: n1" in caplog.text


@pytest.mark.parametrize("incomplete", [False, True])
def test_stale_quarantine_text_is_removed(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    incomplete: bool,
) -> None:
    """Stará karanténa zmizí i tehdy, když je zpráva teď neúplná."""
    sources, requests = _split_note()
    outputs = [_output("n1/1", "první"), _output("n1/2", "druhá")]
    workdir, source, target = _write_case(
        tmp_path, Case(sources, requests, outputs[:1] if incomplete else outputs)
    )
    quarantine = workdir / "quarantine"
    quarantine.mkdir()
    (quarantine / "n1.txt").write_text("starý\n", encoding="utf-8")
    (quarantine / "defects.json").write_text(
        '{"n1": {"Uříznutý překlad": ["n1/2"]}}', encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", collect_argv(workdir, source, target))
    assert collect.main() == (1 if incomplete else 0)
    assert (target / "n1.txt").exists() is not incomplete
    assert not (quarantine / "n1.txt").exists()
    assert json.loads((quarantine / "defects.json").read_text(encoding="utf-8")) == {}


def test_quarantined_note_reports_no_marker_or_content_warnings(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Karanténní zpráva nehlásí měření značek ani poměru obsahu."""
    sources, requests = _split_note("patient " * 40 + "___")
    code, _ = _run(
        collect,
        monkeypatch,
        tmp_path,
        Case(
            sources,
            requests,
            [_output("n1/1", "pacient " * 17), _output("n1/2", "b", "length")],
            markers={"n1/2": 1},
            content_chars={"n1/1": 140},
        ),
    )
    assert code == 0
    assert "Jiný počet značek ___" not in caplog.text
    assert "Poměr obsahu části mimo rozmezí" not in caplog.text
    assert "Chybí značky [[n]]" not in caplog.text
