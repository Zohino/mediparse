"""Konstruovaný text a ruční orákulum řádku entit S76."""

from typing import Final

TEXT: Final = """Allergies:
aspirin

Attending: ___

History of Present Illness:
Patient with diabetes. No pneumonia. Possible atrial fibrillation. Possible COPD.

Family History:
Father had sepsis.

Medications on Admission:
1. aspirin
2. magnesium citrate

Brief Hospital Course:
COPD was treated. Sepsis resolved with antibiotics. Return for chest pain. He received heparin and magnesium citrate. He was intubated. Possible diabetes. No COPD.
"""
EXPECTED: Final = [
    ("allergies", "drugs", "aspirin", "affirmed", True),
    ("diagnoses", "diagnoses", "atrial_fibrillation", "uncertain", True),
    ("diagnoses", "diagnoses", "copd", "affirmed", True),
    ("diagnoses", "diagnoses", "diabetes", "affirmed", True),
    ("diagnoses", "diagnoses", "sepsis", "affirmed", False),
    ("home_medications", "drugs", "aspirin", "affirmed", True),
    ("home_medications", "drugs", "magnesium citrate", "affirmed", True),
    ("hospital_medications", "drugs", "heparin", "affirmed", True),
    ("hospital_medications", "drugs", "magnesium citrate", "affirmed", False),
    ("procedures", "procedures", "216", "affirmed", True),
]
