"""Syntetické připnuté modely a prostředí pro testy nálezů S77."""

from mediparse.domain.environment import Environment
from mediparse.domain.model_mentions import NerModel
from tests.support import fixed_revision

SENTENCES = NerModel(
    library="stanza",
    model="synthetic/stanza",
    revision="a" * 40,
    package="mimic_nocharlm",
)
MODEL = NerModel(
    library="stanza", model="synthetic/stanza", revision="a" * 40, package="i2b2"
)
ENVIRONMENT = Environment(packages={}, source=fixed_revision())
