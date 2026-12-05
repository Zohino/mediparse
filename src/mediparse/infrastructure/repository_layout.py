"""Konvenční kořeny datových korpusů a veřejných výsledků repozitáře."""

from pathlib import Path
from typing import Final

DATA_ROOT = Path("resources/mimic")
RESULTS_ROOT = Path("results")
CORPUS_ROOT = Path("resources/synthetic")
TRANSLATION_ROOT = Path("translation")

CZECH_CORPUS: Final = CORPUS_ROOT / "cs.parquet"

CZECH_COHORT: Final = DATA_ROOT / "cohort-cs.parquet"
