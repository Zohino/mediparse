"""Diagnostika pilotu proti ručnímu orákulu a invariantům rozdělení tokenů."""

from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mediparse.domain.inputs import InvalidInputError
from tests.support import REPOSITORY, load_script


@pytest.mark.parametrize(
    ("case", "source", "texts", "parts", "expected"),
    [
        (
            "A",
            "Name: ___ Unit No: ___\n___ 06:30AM BLOOD WBC-7.2\nSeen by Dr. ___ ___ today.",
            [
                "Jméno: [[1]] Číslo: [[2.]\n[[3]] 06:30 KREV leukocyty 7,2\nViděl dr. [[4]] dnes."
            ],
            [{"markers": 5, "content_chars": 10}],
            {
                ("marker", "other", "kept"): 1,
                ("marker", "other", "malformed"): 1,
                ("marker", "lab", "kept"): 1,
                ("marker", "adjacent", "kept"): 1,
                ("marker", "adjacent", "dropped"): 1,
                ("number", "lab", "kept"): 3,
            },
        ),
        (
            "B",
            "Vitals: T 98.6 HR 72\nWeight 150 lb\n1. Aspirin 81 mg daily for 3 days\nLabs at 06:30.",
            [
                "Vitální funkce: T 37,0 °C, TF 72\nHmotnost 68 kg\n1. Aspirin 81 mg denně po tři dny\nLaboratoř v 6:30."
            ],
            [{"markers": 0, "content_chars": 10}],
            {
                ("number", "temperature", "converted"): 1,
                ("number", "other", "kept"): 2,
                ("number", "weight", "converted"): 1,
                ("number", "list_index", "kept"): 1,
                ("number", "small_integer", "dropped"): 1,
                ("number", "time", "reformatted"): 1,
                ("number", "time", "kept"): 1,
            },
        ),
        (
            "B2",
            "T 98.4",
            ["T 37,2 °C"],
            [{"markers": 0, "content_chars": 10}],
            {("number", "temperature", "converted_inexact"): 1},
        ),
        (
            "C",
            "Patient ___ received 5 units of insulin and was monitored closely overnight on the medical floor without any complications at all.",
            ["Pacient."],
            [{"markers": 1, "content_chars": 110}],
            {
                ("marker", "other", "short_part"): 1,
                ("number", "small_integer", "short_part"): 1,
            },
        ),
        (
            "D",
            "___ and ___",
            ["[[1]] a [[3]]"],
            [{"markers": 2, "content_chars": 10}],
            {("marker", "other", "kept"): 1, ("marker", "other", "renumbered"): 1},
        ),
        (
            "E",
            "3 tablets\n3. Step",
            ["Krok."],
            [{"markers": 0, "content_chars": 10}],
            {("number", "mixed", "dropped"): 2},
        ),
        (
            "F",
            "___ admitted.\n___ discharged ___.",
            ["[[1]] přijat.", "Propuštěn [[3]]."],
            [{"markers": 1, "content_chars": 10}, {"markers": 2, "content_chars": 10}],
            {("marker", "other", "kept"): 2, ("marker", "other", "dropped"): 1},
        ),
        (
            "G",
            "Patient ___ and ___ was monitored overnight. Vitals: T 98.6",
            ["[[1]] a [[3]]: T 37,0 °C."],
            [{"markers": 2, "content_chars": 120}],
            {
                ("marker", "other", "kept"): 1,
                ("marker", "other", "renumbered"): 1,
                ("number", "temperature", "converted"): 1,
            },
        ),
        (
            "H",
            "___ and ___",
            ["[[1]] a [[3]] [2."],
            [{"markers": 2, "content_chars": 10}],
            {("marker", "other", "kept"): 1, ("marker", "other", "malformed"): 1},
        ),
        (
            "I",
            "Tmax 100.4 T 99.1",
            ["Maximální teplota pacienta byla 38,0 °C, dnes je bez horečky."],
            [{"markers": 0, "content_chars": 10}],
            {
                ("number", "temperature", "converted"): 1,
                ("number", "temperature", "dropped"): 1,
            },
        ),
        (
            "J",
            "T 98.6 HR 37",
            ["Tepová frekvence pacienta byla 37 za minutu, stav je stabilizovaný."],
            [{"markers": 0, "content_chars": 10}],
            {("number", "temperature", "dropped"): 1, ("number", "other", "kept"): 1},
        ),
        (
            "K",
            "___ 08:15PM BLOOD WBC-7.2",
            ["[[1]] 20:15 KREV leukocyty 7,2"],
            [{"markers": 1, "content_chars": 10}],
            {
                ("marker", "lab", "kept"): 1,
                ("number", "lab", "reformatted"): 1,
                ("number", "lab", "kept"): 2,
            },
        ),
        (
            "L",
            "Labs at 06:30.",
            ["Laboratoř v 6.30."],
            [{"markers": 0, "content_chars": 10}],
            {("number", "time", "reformatted"): 1, ("number", "time", "kept"): 1},
        ),
        (
            "N",
            "Patient ___ received 5 units of insulin and was monitored closely overnight on the medical floor without any complications at all.",
            ["Pacient."],
            [{"markers": 1, "content_chars": 110}],
            {
                ("marker", "other", "quarantined"): 1,
                ("number", "small_integer", "quarantined"): 1,
            },
        ),
        (
            "midnight",
            "Labs at 12:30AM.",
            ["Laboratoř v 0:30."],
            [{"markers": 0, "content_chars": 10}],
            {("number", "time", "reformatted"): 1, ("number", "time", "kept"): 1},
        ),
        (
            "noon",
            "Labs at 12:30PM.",
            ["Laboratoř v 12:30."],
            [{"markers": 0, "content_chars": 10}],
            {("number", "time", "kept"): 2},
        ),
        (
            "rounded_integer",
            "Temp 98.4",
            ["Teplota pacienta byla 37 °C dnes ráno"],
            [{"markers": 0, "content_chars": 10}],
            {("number", "temperature", "converted"): 1},
        ),
        (
            "round_half_up",
            "T 101.3",
            ["Teplota pacienta byla 39 °C, dnes je bez horečky."],
            [{"markers": 0, "content_chars": 10}],
            {("number", "temperature", "converted"): 1},
        ),
        (
            "celsius",
            "T 37.5",
            ["teplota 37,5 °C pacienta dnes"],
            [{"markers": 0, "content_chars": 10}],
            {("number", "other", "kept"): 1},
        ),
        (
            "adjacent_comma",
            "Dr. ___, ___ today",
            ["Dr. [[1]] dnes"],
            [{"markers": 2, "content_chars": 10}],
            {("marker", "adjacent", "kept"): 1, ("marker", "adjacent", "dropped"): 1},
        ),
        (
            "decimal_other",
            "x 3.5 y",
            ["x y pacient dnes ráno byl"],
            [{"markers": 0, "content_chars": 10}],
            {("number", "other", "dropped"): 1},
        ),
        (
            "colon_before_decimal",
            "Labs at 07:30 and pH 7.30",
            ["Odběr: pH 7.30, laboratoř v 7:30"],
            [{"markers": 0, "content_chars": 10}],
            {
                ("number", "time", "reformatted"): 1,
                ("number", "time", "kept"): 1,
                ("number", "other", "kept"): 1,
            },
        ),
    ],
)
def test_note_defects_examples(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    source: str,
    texts: list[str],
    parts: list[dict[str, int]],
    expected: dict[tuple[str, str, str], int],
) -> None:
    """Akceptační příklady zachovají přesně počty z nezávislého orákula."""
    defects = load_script(REPOSITORY / "translation/defects.py", monkeypatch)
    outputs = [
        {"text": text, "finish_reason": "length" if case == "N" else "stop"}
        for text in texts
    ]
    assert defects.note_defects(outputs, source, parts) == Counter(expected)


@pytest.mark.parametrize(("source", "markers"), [("___", 2), ("[[1]] ___", 1)])
def test_note_defects_refuses_plan_inconsistent_with_source(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    markers: int,
) -> None:
    """Nesoulad plánu odmítne bez zveřejnění zdroje."""
    defects = load_script(REPOSITORY / "translation/defects.py", monkeypatch)
    with pytest.raises(InvalidInputError) as error:
        defects.note_defects(
            [{"text": "Překlad.", "finish_reason": "stop"}],
            source,
            [{"markers": markers, "content_chars": 10}],
        )
    assert source not in str(error.value)


@given(
    st.lists(
        st.sampled_from([
            "___",
            " ",
            "\n",
            "word",
            "3",
            "12.5",
            "T 98.6",
            "150 lb",
            "1. ",
            "06:30AM BLOOD WBC-7.2",
            "08:15PM",
            "15",
        ]),
        max_size=30,
    ).map("".join),
    st.lists(
        st.sampled_from([
            "[[1]]",
            "[[2]]",
            "[[3]]",
            "[2.",
            " ",
            "\n",
            "slovo",
            "37,0",
            "6",
            "3",
            "68",
            "20:15",
        ]),
        max_size=30,
    ).map("".join),
    st.integers(1, 300),
)
def test_note_defects_partition_tokens(source: str, text: str, content: int) -> None:
    """Každý zdrojový token dostane právě jeden výsledek bez násobení cíle."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        defects = load_script(REPOSITORY / "translation/defects.py", monkeypatch)
        markers = len(defects.MARKER.findall(source))
        counts = defects.note_defects(
            [{"text": text, "finish_reason": "stop"}],
            source,
            [{"markers": markers, "content_chars": content}],
        )
        markers_module = load_script(REPOSITORY / "translation/markers.py", monkeypatch)

        assert (
            sum(n for (kind, _, _), n in counts.items() if kind == "marker") == markers
        )
        assert sum(
            n
            for (kind, _, outcome), n in counts.items()
            if kind == "marker" and outcome != "kept"
        ) == len(markers_module.placeholder_problems(text, markers).missing)
        assert sum(n for (kind, _, _), n in counts.items() if kind == "number") == len(
            defects.SOURCE_NUMBER.findall(source)
        )
        assert sum(
            n
            for (kind, _, outcome), n in counts.items()
            if kind == "number" and outcome in {"kept", "reformatted"}
        ) <= len(defects.TARGET_NUMBER.findall(defects.restore(text)))
