"""Veřejné vstupy a pravidla reference pro testy."""

from collections import defaultdict

from mediparse.domain.extraction_reference import ReferenceRules
from mediparse.domain.icd import IcdVersion
from mediparse.infrastructure.diagnosis_candidates_file import load_candidate_prefixes
from mediparse.infrastructure.extraction_terms_file import load_reference_terms
from mediparse.infrastructure.icd_ccs import load_ccs
from mediparse.infrastructure.icd_gems import read_gem_rows
from tests.support import REPOSITORY

ICD = REPOSITORY / "resources/icd"
FIXTURES = REPOSITORY / "tests/fixtures/extraction_reference"


def reference_rules() -> ReferenceRules:
    """Složí pravidla z veřejných map v repu.

    Returns:
        Pravidla všech kandidátů.
    """
    terms = load_reference_terms(REPOSITORY / "config/extraction_terms.json")
    symptoms = defaultdict(set)
    for row in read_gem_rows(ICD / "2018_I9gem.txt", IcdVersion.NINE, IcdVersion.TEN):
        if row.target is not None and row.target.code.startswith("R"):
            symptoms[row.source].add(row.target.code[:3])
    return ReferenceRules(
        terms.keys,
        load_candidate_prefixes(REPOSITORY / "config/diagnosis_candidates.json"),
        terms.factors,
        load_ccs(
            ICD / "Single_Level_CCS_2015.zip",
            "$dxref 2015.csv",
            ICD / "ccs_dx_icd10cm_2019_1.zip",
        ),
        load_ccs(
            ICD / "Single_Level_CCS_2015.zip",
            "$prref 2015.csv",
            ICD / "ccs_pr_icd10pcs_2020_1.zip",
        ),
        {code: frozenset(keys) for code, keys in symptoms.items()},
        {name: key for key, drug in terms.drugs.items() for name in drug.names},
    )
