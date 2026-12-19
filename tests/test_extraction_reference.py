"""Referenční pravidla proti nezávislému orákulu R a ručním příkladům."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.icd import IcdCode, IcdVersion
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.icd_gems import read_gem_rows
from tests.reference_support import FIXTURES, ICD
from tests.support import REPOSITORY_EXTRACTION_TERMS

if TYPE_CHECKING:
    from mediparse.domain.extraction_reference import ReferenceRules


def test_icd_oracle(rules: ReferenceRules) -> None:
    """Počty i otisk všech dvojic odpovídají výpočtu R."""
    universe = set(rules.diagnoses)
    for name, source, target in (
        ("2018_I9gem.txt", IcdVersion.NINE, IcdVersion.TEN),
        ("2018_I10gem.txt", IcdVersion.TEN, IcdVersion.NINE),
    ):
        universe.update(row.source for row in read_gem_rows(ICD / name, source, target))
    pairs = {
        (entity.entity_class.value, entity.key, str(code.version.value), code.code)
        for code in universe
        for entity in rules.diagnosis_entities(code)
    }
    pairs.update(
        (entity.entity_class.value, entity.key, str(code.version.value), code.code)
        for code in rules.procedures
        for entity in rules.procedure_entities(code)
    )
    counts = defaultdict(lambda: defaultdict(lambda: {"9": 0, "10": 0}))
    for cls, key, version, _ in pairs:
        counts[cls][key][version] += 1
    expected = json.loads((FIXTURES / "icd-codes.json").read_text(encoding="utf-8"))
    assert counts == expected["codes"]
    assert len(pairs) == expected["pairs"] == 78384
    assert (
        hashlib.sha256(
            "".join("\t".join(pair) + "\n" for pair in sorted(pairs)).encode()
        ).hexdigest()
        == expected["pairs_sha256"]
    )


@pytest.mark.parametrize(
    ("code", "version", "cls", "key"),
    [
        ("I480", 10, "diagnoses", "atrial_fibrillation"),
        ("I471", 10, "diagnoses", "106"),
        ("78650", 9, "symptoms", "R07"),
        ("R079", 10, "symptoms", "R07"),
        ("R6520", 10, "diagnoses", "sepsis"),
        ("F17210", 10, "health_factors", "smoking"),
        (" i10 ", 10, "diagnoses", "98"),
    ],
)
def test_diagnostic_examples(
    rules: ReferenceRules, code: str, version: int, cls: str, key: str
) -> None:
    """Ruční příklady přiřadí právě jednu správnou entitu."""
    assert rules.diagnosis_entities(
        IcdCode(version=IcdVersion(version), code=code)
    ) == {Entity(EntityClass(cls), key)}


@pytest.mark.parametrize(("code", "version"), [("9604", 9), ("0BH17EZ", 10)])
def test_procedure_is_not_diagnosis(
    rules: ReferenceRules, code: str, version: int
) -> None:
    """Kód výkonu se nepoužije jako diagnóza."""
    icd = IcdCode(version=IcdVersion(version), code=code)
    assert rules.procedure_entities(icd) == {Entity(EntityClass.PROCEDURES, "216")}
    assert not rules.diagnosis_entities(icd)


def test_wrong_version(rules: ReferenceRules) -> None:
    """Verze kódu rozhoduje o přiřazení."""
    assert not rules.diagnosis_entities(IcdCode(version=IcdVersion.NINE, code="I10"))


def test_drug_oracle(rules: ReferenceRules) -> None:
    """Společné příklady léků odlišují vnitřní nedělitelnou mezeru."""
    for name, key in json.loads(
        (FIXTURES / "drug-names.json").read_text(encoding="utf-8")
    ):
        assert rules.drug_entities(name) == (
            frozenset() if key is None else {Entity(EntityClass.DRUGS, key)}
        )


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("Lasix 40 mg", "furosemide"),
        ("KCl", "potassium chloride"),
        ("Aspirin 81 mg", "aspirin"),
        ("Glipizide XL", "glipizide"),
        ("MetFORMIN XR (Glucophage XR)", "metformin"),
        ("Methylprednisolone Sod Succ", "methylprednisolone"),
        ("Mupirocin Cream 2%", "mupirocin"),
        ("Hydrocortisone (Rectal) 2.5% Cream", "hydrocortisone"),
        ("Morphine Sulfate (Oral Solution) 2 mg/mL", "morphine"),
        ("CloniDINE Patch 0.2 mg/24 hr", "clonidine"),
        ("Ferrous Sulfate (Liquid)", "ferrous sulfate"),
        ("Albumin 25%", "albumin"),
        ("Hydrocodone-Acetaminophen (5mg-325mg)", "hydrocodone-acetaminophen"),
        ("Fluticasone-Salmeterol Diskus (100/50)", "fluticasone-salmeterol"),
        ("*NF* Nifedipine", "nifedipine"),
        ("Multivitamin IV", "multivitamins"),
        ("Sertraline (Zoloft)", "sertraline"),
        ("Neostigmine (CVICU Reversal Protocol)", "neostigmine"),
        ("Albumin 25% (25g / 100mL)", "albumin"),
        ("Dextrose 50% 50 mL", "dextrose"),
        ("Timolol Maleate 0.5% Ophth. Drops", "timolol"),
        ("Hydrocortisone Lotion 1%", "hydrocortisone"),
        ("Potassium Phosphate 15 mmol", "potassium phosphate"),
        ("Norepinephrine Bitartrate", "norepinephrine"),
        ("Percocet 5-325 mg", "oxycodone-acetaminophen"),
        ("Oxycodone-Acetaminophen (5-325)", "oxycodone-acetaminophen"),
        ("Hydrocodone-Acetaminophen (7.5/325)", "hydrocodone-acetaminophen"),
        ("Aspirin 81 mg PO", "aspirin"),
        ("Fluticasone 110 mcg/actuation", "fluticasone"),
        ("Hydrocodone Bitartrate-Acetaminophen", "hydrocodone-acetaminophen"),
        ("Aspirin, 81 mg", "aspirin"),
        ("*NF* Chlorhexidine Gluconate 0.12% Oral Rinse", "chlorhexidine"),
        ("Nystatin-Cream", None),
        ("Sertraline (Lasix)", None),
        ("Heparin (Hemodialysis)", None),
        ("Heparin (Flush Protocol)", None),
        ("Dextrose 5% 1000 mL", None),
        ("Sodium Chloride 0.9% 100 mL", None),
        ("Heparin Flush (10 units/ml)", None),
        ("Heparin (CRRT Machine Priming)", None),
        ("Insulin Pump", None),
        ("Lidocaine-Prilocaine", None),
        ("Acetaminophen w/Codeine", None),
        ("Dextrose 5%", None),
        ("0.9% Sodium Chloride", None),
        ("Sodium Chloride 0.9%", None),
        ("Potassium Chl 20 mEq / 1000 mL NS", None),
        ("Magnesium", None),
        ("D5W", None),
    ],
)
def test_drug_name_variants(rules: ReferenceRules, name: str, key: str | None) -> None:
    """Síla, forma a synonyma zachovají látku, údržba linek zůstane vyřazená."""
    assert rules.drug_entities(name) == (
        frozenset() if key is None else {Entity(EntityClass.DRUGS, key)}
    )


@pytest.mark.parametrize("suffix", ["", " 40 mg"])
def test_config_drug_names_keep_entity(rules: ReferenceRules, suffix: str) -> None:
    """Každý výraz configu zachová entitu i s přidanou silou kromě tří výjimek."""
    exceptions = {
        "lidocaine 1% (for picc/midline insertions)",
        "chlorhexidine gluconate 0.12% oral rinse",
        "readi-cat 2 (barium sulfate 2% suspension)",
    }
    drugs = json.loads(REPOSITORY_EXTRACTION_TERMS.read_text(encoding="utf-8"))["drugs"]
    for key, drug in drugs.items():
        for name in (*drug["names"], *drug["keywords_en"], *drug["acronyms_en"]):
            expected = (
                frozenset()
                if suffix and name in exceptions
                else {Entity(EntityClass.DRUGS, key)}
            )
            assert rules.drug_entities(name + suffix) == expected, name + suffix


def test_candidate_without_code_is_rejected(rules: ReferenceRules) -> None:
    """Překlep kandidáta nesmí tiše vytvořit nulovou referenci."""
    with pytest.raises(InvalidInputError, match="procedures/unknown"):
        replace(
            rules, keys={**rules.keys, EntityClass.PROCEDURES: frozenset({"unknown"})}
        )


@pytest.mark.parametrize("name", ["", "Heparin", " heparin"])
def test_invalid_drug_name(rules: ReferenceRules, name: str) -> None:
    """Prázdný nebo nenormalizovaný název se odmítne."""
    with pytest.raises(InvalidInputError, match=re.escape(repr(name))):
        replace(rules, drugs={**rules.drugs, "heparin": (name,)})


def test_drug_without_name(rules: ReferenceRules) -> None:
    """Lék bez názvu nemůže mít referenci."""
    with pytest.raises(InvalidInputError, match="drugs/heparin"):
        replace(
            rules,
            drugs={**rules.drugs, "heparin": ()},
        )


def test_duplicate_drug_name_is_rejected(rules: ReferenceRules) -> None:
    """Název heparin nesmí tiše připadnout warfarinu."""
    with pytest.raises(InvalidInputError, match="heparin"):
        replace(
            rules,
            drugs={**rules.drugs, "warfarin": (*rules.drugs["warfarin"], "heparin")},
        )
