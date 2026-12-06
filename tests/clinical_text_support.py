"""Sdílené syntetické varianty názvů diagnóz pro testy předzpracování."""

from typing import Final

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
