"""Složení pravidel reference z veřejných map a sdílených configů."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from mediparse.domain.extraction_reference import ReferenceRules, symptom_group
from mediparse.domain.icd import IcdVersion
from mediparse.infrastructure.diagnosis_candidates_file import load_candidate_prefixes
from mediparse.infrastructure.extraction_terms_file import load_reference_terms
from mediparse.infrastructure.icd_ccs import load_ccs
from mediparse.infrastructure.icd_gems import read_gem_rows

if TYPE_CHECKING:
    from pathlib import Path


ICD_FILES = (
    "2018_I9gem.txt",
    "Single_Level_CCS_2015.zip",
    "ccs_dx_icd10cm_2019_1.zip",
    "ccs_pr_icd10pcs_2020_1.zip",
)


def load_reference_rules(terms: Path, *, candidates: Path, icd: Path) -> ReferenceRules:
    """Načte pravidla všech kandidátů ze čtyř veřejných map.

    Returns:
        Validovaná pravidla reference.
    """
    vocabulary = load_reference_terms(terms)
    symptoms = defaultdict(set)
    for row in read_gem_rows(icd / "2018_I9gem.txt", IcdVersion.NINE, IcdVersion.TEN):
        if row.target is not None and (group := symptom_group(row.target)) is not None:
            symptoms[row.source].add(group)
    return ReferenceRules(
        vocabulary.keys,
        load_candidate_prefixes(candidates),
        vocabulary.factors,
        load_ccs(
            icd / "Single_Level_CCS_2015.zip",
            "$dxref 2015.csv",
            icd / "ccs_dx_icd10cm_2019_1.zip",
        ),
        load_ccs(
            icd / "Single_Level_CCS_2015.zip",
            "$prref 2015.csv",
            icd / "ccs_pr_icd10pcs_2020_1.zip",
        ),
        {code: frozenset(keys) for code, keys in symptoms.items()},
        {key: drug.names for key, drug in vocabulary.drugs.items()},
    )
