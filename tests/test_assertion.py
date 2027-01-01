"""Ruční a plánové orákulum asertace zmínek."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Final

import pytest

from mediparse.domain.assertion import AssertionClassifier, AssertionStatus
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.note_sections import section_spans
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from mediparse.synthetic.infrastructure.synthetic_corpus import CorpusDirectory
from tests.section_support import REPOSITORY_LEXICON
from tests.support import REPOSITORY_ASSERTION_RULES, REPOSITORY_CORPUS

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.domain.gazetteer import Gazetteer
    from mediparse.synthetic.domain.note_plan import NotePlan


CLASSIFIER: Final = AssertionClassifier(
    load_assertion_rules(REPOSITORY_ASSERTION_RULES)
)


@pytest.mark.parametrize(
    "violation",
    [
        "reach-exception",
        "reach-without-negated",
        "two-statuses",
        "two-roles",
        "uppercase",
        "affirmed",
        "spelling-roles",
        "phrase-end",
        "negated_prefixes",
        "negated_suffixes",
        "negated_answers",
    ],
)
def test_invalid_rules(tmp_path: Path, violation: str) -> None:
    """Loader odmítne nejednoznačné a nenormalizované fráze i tvrzený signál."""
    rules = json.loads(REPOSITORY_ASSERTION_RULES.read_text(encoding="utf-8"))
    match violation:
        case "reach-without-negated":
            del rules["cues"]["negated"]
            rules["negation_reach"]["exceptions"] = {}
        case "reach-exception":
            rules["negation_reach"]["exceptions"] = {"nott": 2}
        case "two-statuses":
            rules["cues"]["uncertain"]["before"].append("no")
        case "two-roles":
            rules["pseudo"].append("but")
        case "spelling-roles":
            rules["terminations"].append("non stemi")
        case "phrase-end":
            rules["cues"]["negated"]["before"].append("no,")
        case "uppercase":
            rules["cues"]["negated"]["before"].append("NO")
        case "negated_prefixes" | "negated_suffixes" | "negated_answers":
            rules[violation] = []
        case "affirmed":
            rules["cues"]["affirmed"] = {"before": [], "after": []}
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(rules), encoding="utf-8")
    with pytest.raises(InvalidInputError):
        load_assertion_rules(path)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Denies fever,\nChest pain",
            [("fever", "negated"), ("Chest pain", "negated")],
        ),
        ("no fever,\n1. diabetes", [("fever", "negated"), ("diabetes", "affirmed")]),
        ("pneumonia was ruled\nout", [("pneumonia", "negated")]),
        ("acute non-STEMI", [("STEMI", "affirmed")]),
        (
            "No still's disease, fever",
            [("still's disease", "negated"), ("fever", "negated")],
        ),
        (
            "NO FEVER OR PATIENT BEING TREATED TODAY FOR DIABETES",
            [("FEVER", "negated"), ("DIABETES", "negated")],
        ),
        (
            "no doctor visit scheduled this morning about diabetes",
            [("diabetes", "affirmed")],
        ),
        ("did not respond well to diabetes", [("diabetes", "affirmed")]),
        ("does not have any diabetes", [("diabetes", "negated")]),
        (
            "Denies fever, chills, weight loss, night sweats, or chest pain",
            [
                ("fever", "negated"),
                ("weight loss", "negated"),
                ("chest pain", "negated"),
            ],
        ),
        (
            "no fever and patient being treated today for diabetes",
            [("fever", "negated"), ("diabetes", "negated")],
        ),
        (
            "no fever and patient being treated again today for diabetes",
            [("fever", "negated"), ("diabetes", "affirmed")],
        ),
        (
            "no fever or patient being treated today for diabetes",
            [("fever", "negated"), ("diabetes", "negated")],
        ),
        (
            "no fever/patient being treated today for diabetes",
            [("fever", "negated"), ("diabetes", "negated")],
        ),
        (
            "possible new small left lower lobe bacterial pneumonia",
            [("pneumonia", "uncertain")],
        ),
        (
            "pneumonia in the left lower lobe of the lung was ruled out",
            [("pneumonia", "negated")],
        ),
        ("mother did not respond well to diabetes", [("diabetes", "family_history")]),
        ("no evidence of diabetes", [("diabetes", "negated")]),
        ("no  evidence\nof diabetes", [("diabetes", "negated")]),
        ("DENIES DIABETES", [("DIABETES", "negated")]),
        ("No diabetes. Diabetes", [("diabetes", "negated"), ("Diabetes", "affirmed")]),
        ("No fever; diabetes", [("fever", "negated"), ("diabetes", "affirmed")]),
        ("Do Not Resuscitate", [("Do Not Resuscitate", "affirmed")]),
        ("do not intubate, do not resuscitate", [("do not resuscitate", "affirmed")]),
        (
            "Do not resuscitate, diabetes",
            [("Do not resuscitate", "affirmed"), ("diabetes", "affirmed")],
        ),
        (
            "tobacco use: none, diabetes",
            [("tobacco use", "negated"), ("diabetes", "affirmed")],
        ),
        ("Diabetes: no fever", [("Diabetes", "affirmed"), ("fever", "negated")]),
        ("smoking history: never", [("smoking history", "negated")]),
        ("non-ischemic cardiomyopathy", [("ischemic cardiomyopathy", "negated")]),
        ("pre-diabetes", [("diabetes", "negated")]),
        ("fever-free", [("fever", "negated")]),
        ("non STEMI", [("STEMI", "affirmed")]),
        ("do-not-intubate, diabetes", [("diabetes", "affirmed")]),
        ("non-STEMI, diabetes", [("STEMI", "affirmed"), ("diabetes", "affirmed")]),
        (
            "no fever, denies chest pain. Mother: breast cancer",
            [
                ("fever", "negated"),
                ("chest pain", "negated"),
                ("breast cancer", "family_history"),
            ],
        ),
        (
            "No pneumonia but has diabetes",
            [("pneumonia", "negated"), ("diabetes", "affirmed")],
        ),
        (
            "no fever and was admitted with pneumonia",
            [("fever", "negated"), ("pneumonia", "affirmed")],
        ),
        (
            "Denies fever, chills,\nchest pain",
            [("fever", "negated"), ("chest pain", "negated")],
        ),
        (
            "denies chest pain\nor fever",
            [("chest pain", "negated"), ("fever", "negated")],
        ),
        ("no fever,\n- diabetes", [("fever", "negated"), ("diabetes", "affirmed")]),
        (
            "No diabetes\nHypertension",
            [("diabetes", "negated"), ("Hypertension", "affirmed")],
        ),
        (
            "No diabetes\n\nhypertension",
            [("diabetes", "negated"), ("hypertension", "affirmed")],
        ),
        ("pneumonia was ruled out", [("pneumonia", "negated")]),
        ("pneumonia not ruled out", [("pneumonia", "uncertain")]),
        ("cannot rule out pneumonia", [("pneumonia", "uncertain")]),
        ("possible pneumonia", [("pneumonia", "uncertain")]),
        ("If pneumonia is possible, call", [("pneumonia", "hypothetical")]),
        ("Return if you have chest pain", [("chest pain", "hypothetical")]),
        (
            "acetaminophen as needed for headache",
            [("acetaminophen", "affirmed"), ("headache", "hypothetical")],
        ),
        ("mother with possible diabetes", [("diabetes", "family_history")]),
        ("No family history of diabetes", [("diabetes", "negated")]),
        ("history of diabetes", [("diabetes", "affirmed")]),
        ("no change in COPD", [("COPD", "affirmed")]),
        ("T 98.4 no fever", [("fever", "negated")]),
        ("no fever 98.4 diabetes", [("fever", "negated"), ("diabetes", "negated")]),
    ],
)
def test_statuses(
    gazetteer: Gazetteer, text: str, expected: list[tuple[str, str]]
) -> None:
    """Stavy a zachované zmínky odpovídají ručnímu čtení vět briefu."""
    mentions = GazetteerSearch(gazetteer).mentions(text)
    statuses = CLASSIFIER.statuses(text, mentions, ())
    assert [
        (text[span.start : span.end], status)
        for span, status in zip(mentions, statuses, strict=True)
    ] == expected


def test_negated_entity_is_kept(gazetteer: Gazetteer) -> None:
    """Negovaný diabetes zůstává entitou diagnózy diabetes."""
    text = "no evidence of diabetes"
    mentions = GazetteerSearch(gazetteer).mentions(text)
    assert CLASSIFIER.statuses(text, mentions, ()) == (AssertionStatus.NEGATED,)
    assert [
        gazetteer.entities_of(text[span.start : span.end]) for span in mentions
    ] == [frozenset({Entity(EntityClass.DIAGNOSES, "diabetes")})]


def test_planned_statuses(
    gazetteer: Gazetteer, repository_plans: tuple[NotePlan, ...]
) -> None:
    """Všech 411 plánovaných zmínek zachová stav z plánu před vznikem textu."""
    notes = CorpusDirectory(REPOSITORY_CORPUS).notes(Language.EN)
    count = 0
    for plan in repository_plans:
        text = notes[plan.note_id]
        mentions = GazetteerSearch(gazetteer).mentions(text)
        statuses = CLASSIFIER.statuses(
            text, mentions, section_spans(plan.note_id, text, REPOSITORY_LEXICON)
        )
        for planned in plan.mentions:
            actual = {
                status
                for span, status in zip(mentions, statuses, strict=True)
                if Entity(EntityClass.DIAGNOSES, planned.diagnosis)
                in gazetteer.entities_of(text[span.start : span.end])
            }
            if planned.status in {"affirmed", "affirmed_uncoded"}:
                assert AssertionStatus.AFFIRMED in actual, (plan.note_id, planned)
            else:
                assert actual == {planned.status}, (plan.note_id, planned, actual)
            count += 1
    assert count == 411


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Social History:\nsmoking\nFamily History:\nDiabetes in father. No COPD.\nPhysical Exam:\nfever",
            {"Diabetes": "family_history", "COPD": "negated", "fever": "affirmed"},
        ),
        ("Family History:Diabetes", {"Diabetes": "family_history"}),
    ],
)
def test_family_section(
    gazetteer: Gazetteer, text: str, expected: dict[str, str]
) -> None:
    """Rodinný oddíl zahrnuje začátek těla a nepřebije negaci."""
    mentions = GazetteerSearch(gazetteer).mentions(text)
    statuses = CLASSIFIER.statuses(
        text, mentions, section_spans("synthetic", text, REPOSITORY_LEXICON)
    )
    by_mention = {
        text[span.start : span.end]: status
        for span, status in zip(mentions, statuses, strict=True)
    }
    assert {term: by_mention[term] for term in expected} == expected


@pytest.mark.parametrize(
    ("text", "status", "cue"),
    [
        ("No pneumonia.", "negated", "no"),
        ("Pneumonia unlikely.", "negated", "unlikely"),
        ("Possible COPD, not confirmed.", "uncertain", "possible"),
        ("Possible COPD.", "uncertain", "possible"),
        ("Return for chest pain.", "hypothetical", "return for"),
        ("Father had sepsis.", "family_history", "father"),
        ("COPD.", "affirmed", None),
        ("Diabetes: none.", "negated", "<affix>"),
        ("Family History:\nSepsis", "family_history", "<family_section>"),
        ("Family History:\nsepsis", "family_history", "family"),
        ("Possible or probable COPD.", "uncertain", "probable"),
    ],
)
def test_deciding_cue(
    gazetteer: Gazetteer, text: str, status: str, cue: str | None
) -> None:
    """Rozhodující signál odpovídá pravidlům a nejbližší shodě stavu."""
    mentions = GazetteerSearch(gazetteer).mentions(text)
    assert CLASSIFIER.assessments(
        text, mentions, section_spans("synthetic", text, REPOSITORY_LEXICON)
    ) == ((status, cue),)
