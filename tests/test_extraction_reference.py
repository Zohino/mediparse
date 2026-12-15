"""Referenční pravidla proti nezávislému orákulu R a ručním příkladům."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.extraction_reference import Entity, ReferenceRules
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.icd import IcdCode, IcdVersion
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.icd_gems import read_gem_rows
from mediparse.infrastructure.reference_rules_file import load_reference_rules
from tests.reference_support import FIXTURES, ICD, reference_rules
from tests.support import REPOSITORY_DIAGNOSIS_CANDIDATES, REPOSITORY_EXTRACTION_TERMS

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def rules() -> ReferenceRules:
    """Načte pravidla reference.

    Returns:
        Pravidla nad veřejnými mapami.
    """
    return reference_rules()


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


def test_duplicate_drug_name_is_rejected(tmp_path: Path) -> None:
    """Název heparin nesmí tiše připadnout warfarinu."""
    terms = json.loads(REPOSITORY_EXTRACTION_TERMS.read_text(encoding="utf-8"))
    terms["drugs"]["warfarin"]["names"].append("heparin")
    path = tmp_path / "terms.json"
    path.write_text(json.dumps(terms), encoding="utf-8")
    with pytest.raises(InvalidInputError, match="heparin"):
        load_reference_rules(path, candidates=REPOSITORY_DIAGNOSIS_CANDIDATES, icd=ICD)
