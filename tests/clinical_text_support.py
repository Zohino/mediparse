"""Sdílené syntetické varianty názvů diagnóz pro testy předzpracování."""

from typing import Final

from mediparse.infrastructure.diagnosis_candidates_file import load_text_normalization
from tests.support import REPOSITORY_DIAGNOSIS_CANDIDATES

REPOSITORY_NORMALIZATION: Final = load_text_normalization(
    REPOSITORY_DIAGNOSIS_CANDIDATES, variants=True
)

REWRITE_VARIANTS: Final = {
    "T2DM": "diabetes",
    "NIDDM": "diabetes",
    "IDDM": "diabetes",
    "PNA": "pneumonia",
    "afib": "atrial fibrillation",
    "a-fib": "atrial fibrillation",
    "a fib": "atrial fibrillation",
    "kindey": "kidney",
}
