"""Složení pravidel reference z veřejných map a sdílených configů."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from mediparse.domain.extraction_reference import ReferenceRules, symptom_group
from mediparse.domain.icd import IcdVersion
from mediparse.infrastructure.diagnosis_candidates_file import load_candidate_prefixes
from mediparse.infrastructure.extraction_terms_file import load_extraction_terms
from mediparse.infrastructure.icd_ccs import load_ccs
from mediparse.infrastructure.icd_gems import read_gem_rows

if TYPE_CHECKING:
    from pathlib import Path


ICD_GEMS = "2018_I9gem.txt"
CCS_ICD9 = "Single_Level_CCS_2015.zip"
CCS_DIAGNOSES = "ccs_dx_icd10cm_2019_1.zip"
CCS_PROCEDURES = "ccs_pr_icd10pcs_2020_1.zip"
ICD_FILES = (ICD_GEMS, CCS_ICD9, CCS_DIAGNOSES, CCS_PROCEDURES)


def load_reference_rules(terms: Path, *, candidates: Path, icd: Path) -> ReferenceRules:
    """Načte pravidla všech kandidátů ze čtyř veřejných map.

    Returns:
        Validovaná pravidla reference.
    """
    vocabulary = load_extraction_terms(terms)
    symptoms = defaultdict(set)
    for row in read_gem_rows(icd / ICD_GEMS, IcdVersion.NINE, IcdVersion.TEN):
        if row.target is not None and (group := symptom_group(row.target)) is not None:
            symptoms[row.source].add(group)
    return ReferenceRules(
        keys=vocabulary.keys,
        pool=load_candidate_prefixes(candidates),
        factors=vocabulary.factors,
        diagnoses=load_ccs(
            icd / CCS_ICD9,
            "$dxref 2015.csv",
            icd / CCS_DIAGNOSES,
        ),
        procedures=load_ccs(
            icd / CCS_ICD9,
            "$prref 2015.csv",
            icd / CCS_PROCEDURES,
        ),
        symptoms={code: frozenset(keys) for code, keys in symptoms.items()},
        drugs={
            key: (
                *drug.names,
                *drug.keywords_en,
                *map(str.lower, drug.acronyms_en),
            )
            for key, drug in vocabulary.drugs.items()
        },
    )
