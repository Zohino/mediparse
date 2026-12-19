"""Ověření výrazů výkonů dvojicemi CMS GEMs pro výkony.

Dvojice pocházejí z kopie NBER, vydání před FY2018. Lumbální punkce 009U3ZX
stojí na popisu kódu. Částečné přesuny stojí na názvech kódů, ne na GEMs:
ty vedou 5A09358 na 9391, 0W9G3ZX na 5429 a 02H633Z na 3711.
Výčet přesunů není úplný.

Přesuny kategorií jsou vlastnost map HCUP CCS; oprava výrazů po měření by
změnila výběr entit. Proto výjimky zachováváme jako očekávaná data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.icd import IcdCode, IcdVersion
from mediparse.infrastructure.extraction_config import load_entity_selection
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from tests.reference_support import reference_rules
from tests.support import (
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_ENTITY_SELECTION,
    REPOSITORY_EXTRACTION_TERMS,
)

if TYPE_CHECKING:
    from mediparse.domain.extraction_reference import ReferenceRules
    from mediparse.domain.gazetteer import Gazetteer

PROCEDURE_TERMS = (
    (
        "54",
        "3893",
        "02HV33Z",
        "54",
        (
            "central venous catheter",
            "central line",
            "peripherally inserted central catheter",
            "PICC",
        ),
    ),
    ("54", "3891", "03HB33Z", "54", ("arterial line", "arterial catheter")),
    ("54", "3892", "06H033T", "54", ("umbilical venous catheter",)),
    ("216", "9604", "0BH17EZ", "216", ("intubation", "intubated", "endotracheal tube")),
    (
        "216",
        "9671",
        "5A1945Z",
        "216",
        ("mechanical ventilation", "mechanically ventilated"),
    ),
    (
        "216",
        "9390",
        "5A09357",
        "216",
        ("continuous positive airway pressure", "noninvasive ventilation"),
    ),
    (
        "223",
        "966",
        "3E0G36Z",
        "223",
        ("enteral nutrition", "tube feeding", "tube feeds"),
    ),
    (
        "223",
        "9915",
        "3E0436Z",
        "223",
        ("parenteral nutrition", "total parenteral nutrition", "TPN"),
    ),
    (
        "58",
        "3995",
        "5A1D60Z",
        "58",
        (
            "hemodialysis",
            "haemodialysis",
            "continuous venovenous hemofiltration",
            "continuous renal replacement therapy",
            "CVVH",
            "CVVHD",
            "CRRT",
        ),
    ),
    ("98", "5185", "0F9C8ZZ", "98", ("endoscopic sphincterotomy",)),
    ("98", "5187", "0F798DZ", "98", ("biliary stent",)),
    ("98", "5293", "0F7D8DZ", "98", ("pancreatic stent",)),
    ("98", "5101", "0F943ZZ", "98", ("percutaneous cholecystostomy",)),
    ("98", "9641", "3C1ZX8Z", "231", ("biliary tube irrigation",)),
    ("98", "5298", "0F7D8ZZ", "98", ("pancreatic duct dilation",)),
    ("98", "5188", "0FC98ZZ", "98", ("endoscopic bile stone removal",)),
    ("98", "5186", "0F9980Z", "98", ("nasobiliary tube",)),
    (
        "50",
        "3961",
        "5A1221Z",
        "50",
        ("cardiopulmonary bypass", "extracorporeal circulation", "CPB"),
    ),
    ("50", "3965", "5A15223", "50", ("extracorporeal membrane oxygenation", "ECMO")),
    ("50", "3963", "3E080GC", "63", ("cardioplegia",)),
    ("37", "3322", "0BJ08ZZ", "37", ("bronchoscopy", "bronchoscopic")),
    ("37", "3324", "0BB38ZX", "37", ("bronchial biopsy",)),
    ("37", "3327", "0BBC8ZX", "37", ("transbronchial biopsy",)),
    (
        "88",
        "5491",
        "0W9G3ZZ",
        "88",
        ("paracentesis", "abdominal paracentesis", "peritoneal tap"),
    ),
    (
        "4",
        "0331",
        "009U3ZX",
        "4",
        ("lumbar puncture", "spinal tap", "diagnostic spinal puncture"),
    ),
)


@pytest.fixture(scope="module")
def gazetteer() -> Gazetteer:
    """Načte veřejný slovník.

    Returns:
        Slovník výrazů z konfigurace repozitáře.
    """
    return load_gazetteer(REPOSITORY_EXTRACTION_TERMS, REPOSITORY_DIAGNOSIS_CANDIDATES)


@pytest.fixture(scope="module")
def rules() -> ReferenceRules:
    """Načte veřejné mapy reference.

    Returns:
        Pravidla včetně kategorií výkonů v obou érách.
    """
    return reference_rules()


@pytest.mark.parametrize("case", PROCEDURE_TERMS)
def test_terms_keep_category_across_eras(
    gazetteer: Gazetteer,
    rules: ReferenceRules,
    case: tuple[str, str, str, str, tuple[str, ...]],
) -> None:
    """Výrazy i kódy mají očekávané kategorie včetně úplných přesunů."""
    category, icd9, icd10, icd10_category, terms = case
    for term in terms:
        assert gazetteer.entities_of(term) == {Entity(EntityClass.PROCEDURES, category)}
    assert rules.procedures[IcdCode(version=IcdVersion.NINE, code=icd9)] == category
    assert (
        rules.procedures[IcdCode(version=IcdVersion.TEN, code=icd10)] == icd10_category
    )


def test_selected_terms_are_covered(gazetteer: Gazetteer) -> None:
    """Tabulka pokrývá právě všechny výrazy aktuálně vybraných výkonů."""
    selection = load_entity_selection(REPOSITORY_ENTITY_SELECTION)
    selected = {
        Entity(EntityClass.PROCEDURES, key)
        for key in selection.entities[EntityClass.PROCEDURES]
    }
    covered = set()
    for _, _, _, _, terms in PROCEDURE_TERMS:
        covered.update(terms)
    actual = set()
    for vocabulary in (gazetteer.phrases, gazetteer.acronyms):
        actual.update(
            term for term, entities in vocabulary.items() if entities & selected
        )
    assert covered == actual


@pytest.mark.parametrize(
    ("version", "code", "category"),
    [
        (IcdVersion.TEN, "5A09358", "217"),
        (IcdVersion.TEN, "0W9G3ZX", "97"),
        (IcdVersion.TEN, "009U3ZZ", "8"),
        (IcdVersion.TEN, "02H633Z", "63"),
        (IcdVersion.NINE, "3895", "63"),
    ],
)
def test_partial_era_shift(
    rules: ReferenceRules, version: IcdVersion, code: str, category: str
) -> None:
    """Varianty ventilace, punkcí a žilních katétrů patří do jiné kategorie."""
    assert rules.procedures[IcdCode(version=version, code=code)] == category
